"""Copy completed PeakCut clips to a separate folder for manual upload.

This companion script reads finished job files and copies rendered MP4s,
covers, and upload notes. It does not change PeakCut jobs or publish anything.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "data" / "users" / "u_local"
DEFAULT_DESTINATION = ROOT.parent / "PeakCut-Clips" / "ready"
LOGGER = logging.getLogger("peakcut_clip_export")


def _report(message):
    print(message, flush=True)
    LOGGER.info(message)


def _safe_name(value):
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "item")).strip("_-")
    return value[:80] or "item"


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _choose_target(destination, stem, suffix, source_hash):
    for version in range(1, 1000):
        tail = "" if version == 1 else f"-copy{version}"
        target = destination / f"{stem}{tail}{suffix}"
        if not target.exists():
            return target, False
        if target.is_file() and _digest(target) == source_hash:
            return target, True
    raise RuntimeError(f"Too many existing copies for {stem}{suffix}")


def _copy_immutable(source, destination, stem):
    digest = _digest(source)
    target, already_there = _choose_target(destination, stem, source.suffix.lower(), digest)
    if already_there:
        return target, False
    with tempfile.NamedTemporaryFile(prefix=".peakcut-export-", suffix=".tmp", dir=destination, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        shutil.copy2(source, temporary)
        os.rename(temporary, target)  # same-volume rename; fails rather than replacing an existing file
    finally:
        temporary.unlink(missing_ok=True)
    return target, True


def _metadata(clip):
    lines = []
    title = clip.get("title") or clip.get("hook")
    if title:
        lines.extend(("Title", str(title), ""))
    if clip.get("description"):
        lines.extend(("Description", str(clip["description"]).strip(), ""))
    tags = clip.get("hashtags") or []
    if isinstance(tags, str):
        tags = tags.replace(",", " ").split()
    if tags:
        lines.extend(("Hashtags", " ".join("#" + str(tag).lstrip("#") for tag in tags), ""))
    if clip.get("start") is not None and clip.get("end") is not None:
        lines.extend(("Source time", f"{clip['start']}–{clip['end']} seconds", ""))
    return "\n".join(lines).rstrip() + "\n" if lines else ""


def export_once(source_root, destination, include_video_jobs=False, viral_destination=None, own_creator="",
                require_censor_version=None):
    source_root = source_root.resolve()
    destination = destination.resolve()
    viral_destination = Path(viral_destination).resolve() if viral_destination else None
    own_creator = str(own_creator or "").strip().casefold()
    if not source_root.is_dir():
        raise FileNotFoundError(f"PeakCut jobs folder not found: {source_root}")
    copied = skipped = missing = 0
    for job_file in sorted(source_root.rglob("job.json")):
        try:
            job = json.loads(job_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _report(f"Skipping unreadable job file: {job_file} ({exc})")
            skipped += 1
            continue
        if job.get("status") != "done":
            skipped += 1
            continue
        is_live = job.get("kind") == "live" or job.get("was_live")
        if not is_live:
            source = job.get("source") or {}
            source_url = str(source.get("url") or "")
            source_type = str(source.get("type") or "").casefold()
            creator = str(job.get("creator") or "").strip()
            parsed_url = urlsplit(source_url)
            is_twitch_vod = (source_type == "url" and bool(creator)
                             and parsed_url.hostname in ("twitch.tv", "www.twitch.tv", "m.twitch.tv")
                             and parsed_url.path.startswith("/videos/"))
            if not (include_video_jobs and is_twitch_vod):
                skipped += 1
                continue
        creator = str(job.get("creator") or "").strip().casefold()
        clip_destination = (viral_destination if viral_destination and creator and own_creator
                            and creator != own_creator else destination)
        job_id = _safe_name(job.get("id") or job_file.parent.name)
        clips_dir = job_file.parent / "clips"
        for clip in job.get("clips") or []:
            if clip.get("status") != "done":
                skipped += 1
                continue
            if require_censor_version is not None and clip.get("censor_version", 0) < require_censor_version:
                skipped += 1
                continue
            raw_file = str(clip.get("file") or "")
            filename = Path(raw_file).name
            if not filename or filename != raw_file:
                _report(f"Skipping unsafe clip filename in {job_file.parent.name}")
                skipped += 1
                continue
            video = clips_dir / filename
            if not video.is_file():
                _report(f"Missing finished clip: {video}")
                missing += 1
                continue

            stem = f"{job_id}_{_safe_name(clip.get('id') or video.stem)}"
            clip_destination.mkdir(parents=True, exist_ok=True)
            target, did_copy = _copy_immutable(video, clip_destination, stem)
            copied += int(did_copy)
            if did_copy:
                _report(f"Exported {target.name}")

            cover_name = Path(str(clip.get("cover") or f"{video.stem}.jpg")).name
            cover = clips_dir / cover_name
            if cover_name and cover.is_file():
                _, cover_copied = _copy_immutable(cover, clip_destination, stem + "_cover")
                copied += int(cover_copied)

            note = _metadata(clip)
            if note:
                note_path = clip_destination / f"{stem}.txt"
                if not note_path.exists():
                    note_path.write_text(note, encoding="utf-8")
                    copied += 1
                elif note_path.read_text(encoding="utf-8") != note:
                    _report(f"Keeping existing metadata note unchanged: {note_path.name}")
                    skipped += 1
    return {"copied": copied, "skipped": skipped, "missing": missing}


def main():
    parser = argparse.ArgumentParser(description="Copy completed PeakCut clips to a manual-upload folder.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--watch", action="store_true", help="Repeat the scan until stopped with Ctrl+C.")
    parser.add_argument("--interval-seconds", type=int, default=60)
    parser.add_argument("--log-file", type=Path, help="Optional log file for background use.")
    parser.add_argument("--include-video-jobs", action="store_true",
                        help="Also export completed Twitch VOD jobs assigned to a streamer profile.")
    parser.add_argument("--viral-destination", type=Path,
                        help="Send clips from creators other than --own-creator to a separate folder.")
    parser.add_argument("--own-creator", default="",
                        help="Your channel profile ID; clips from other profiles go to --viral-destination.")
    parser.add_argument("--require-censor-version", type=int,
                        help="Only export clips rendered with this profanity-censor version or newer.")
    args = parser.parse_args()
    if args.interval_seconds < 5:
        parser.error("interval seconds must be at least 5")
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=args.log_file, encoding="utf-8", level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s")
    while True:
        try:
            result = export_once(args.source_root, args.destination, args.include_video_jobs,
                                 args.viral_destination, args.own_creator, args.require_censor_version)
        except Exception:
            LOGGER.exception("Clip export scan failed")
            if not args.watch:
                raise
            time.sleep(args.interval_seconds)
            continue
        if any(result.values()):
            _report(f"Scan complete: {result}")
        if not args.watch:
            break
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
