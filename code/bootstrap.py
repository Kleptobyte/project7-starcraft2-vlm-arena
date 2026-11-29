"""Install verified SC2 assets and build the container. Never starts a game."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import subprocess
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE_URL = "https://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip"
ARCHIVE_SHA256 = "1052f249f30a242bf5e17cc3315324919f9689307ca6dbcdb30bb41ea3004884"
ARCHIVE_BYTES = 4115224017
MAP_SHA256 = "e699838666a5b27754fc82e97342559186e5edd1ae29b0f2c3aaa711a616107d"
SC2_LICENSE = "https://github.com/Blizzard/s2client-proto#downloads"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def validate_game(game):
    game = Path(game).expanduser().resolve()
    for name in ("Versions/Base75689/SC2_x64", "Maps/Melee/Flat64.SC2Map"):
        if not (game / name).is_file():
            raise ValueError(f"Missing Linux SC2 4.10 asset: {game / name}")
    if not (game / "SC2Data").is_dir():
        raise ValueError("Missing SC2Data directory")
    if digest(game / "Maps/Melee/Flat64.SC2Map") != MAP_SHA256:
        raise ValueError("Flat64 map differs from the official SC2 4.10 archive")
    return game


def verify_archive(archive):
    archive = Path(archive)
    if archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA256:
        raise ValueError("SC2 archive size or SHA-256 mismatch")
    # Validate paths even though the complete archive digest is pinned.
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            path = PurePosixPath(member.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                    or not path.parts or path.parts[0] != "StarCraftII"
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Unexpected archive member: {member.filename}")


def install_game(archive, game):
    game = Path(game).expanduser().resolve()
    if game.exists():
        return validate_game(game)
    verify_archive(archive)
    if not shutil.which("unzip"):
        raise RuntimeError("unzip is required to extract the encrypted SC2 archive")
    game.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sc2-extract-", dir=game.parent) as staging:
        # Blizzard publishes this password alongside the AI/ML license.
        subprocess.run(["unzip", "-q", "-P", "iagreetotheeula", str(Path(archive).resolve()),
                        "-d", staging], check=True, timeout=600)
        extracted = validate_game(Path(staging) / "StarCraftII")
        extracted.rename(game)
    return game


def download_archive(destination):
    destination = Path(destination)
    if destination.exists():
        verify_archive(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".zip.part")
    try:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response, temporary.open("wb") as output:
            total = 0
            while block := response.read(8 * 1024 * 1024):
                total += len(block)
                if total > ARCHIVE_BYTES:
                    raise ValueError("Download exceeds the expected archive size")
                output.write(block)
        verify_archive(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def colima_start_args(profile, exists):
    command = ["colima", "start", "--profile", profile, "--activate=false"]
    if not exists:
        command += ["--cpu", "4", "--memory", "8", "--disk", "40"]
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            command += ["--arch", "aarch64", "--vm-type", "vz", "--vz-rosetta",
                        "--mount-type", "virtiofs"]
    return command


def build_image(context, profile, image):
    started = False
    failure = None
    try:
        if profile:
            inventory = subprocess.check_output(["colima", "list", "--json"], text=True, timeout=30)
            items = (json.loads(line) for line in inventory.splitlines() if line.strip())
            item = next((x for x in items if x["name"] == profile), None)
            if item is None or item["status"] != "Running":
                started = True
                subprocess.run(colima_start_args(profile, item is not None), check=True, timeout=300)
        subprocess.run(["docker", "--context", context, "build", "--platform", "linux/amd64",
                        "--tag", image, str(ROOT)], check=True, timeout=900)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if started:
            try:
                subprocess.run(["colima", "stop", "--profile", profile], check=True, timeout=60)
            except Exception as cleanup:
                if failure is not None:
                    raise RuntimeError(f"Setup failed: {failure}; VM cleanup also failed: {cleanup}") from failure
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sc2-path", type=Path, default=ROOT / "assets/StarCraftII")
    parser.add_argument("--archive", type=Path, help="Use an already downloaded official archive")
    parser.add_argument("--download-sc2", action="store_true")
    parser.add_argument("--accept-sc2-license", action="store_true", help=SC2_LICENSE)
    parser.add_argument("--assets-only", action="store_true", help="Skip the Docker build")
    parser.add_argument("--colima-profile", help="Create/start this dedicated profile for the build, then restore it")
    parser.add_argument("--docker-context", help="Default: colima-PROFILE, otherwise current Docker context")
    parser.add_argument("--image", default="sc2-arena:local")
    args = parser.parse_args()
    if args.archive and args.download_sc2:
        parser.error("Choose --archive or --download-sc2")
    if (args.archive or args.download_sc2) and not args.accept_sc2_license:
        parser.error("Read " + SC2_LICENSE + " and pass --accept-sc2-license to extract its assets")
    if args.colima_profile and args.docker_context and args.docker_context != "colima-" + args.colima_profile:
        parser.error("--docker-context must match the selected Colima profile")
    game = args.sc2_path.expanduser().resolve()
    if args.download_sc2 and not game.exists():
        archive = download_archive(ROOT / "assets/SC2.4.10.zip")
        install_game(archive, game)
    elif args.archive:
        install_game(args.archive, game)
    else:
        validate_game(game)
    if not args.assets_only:
        context = args.docker_context or ("colima-" + args.colima_profile if args.colima_profile else
                  subprocess.check_output(["docker", "context", "show"], text=True, timeout=10).strip())
        build_image(context, args.colima_profile, args.image)
    print(json.dumps({"sc2_path": str(game), "map_sha256": MAP_SHA256,
                      "image": None if args.assets_only else args.image, "game_launched": False}))


if __name__ == "__main__":
    main()
