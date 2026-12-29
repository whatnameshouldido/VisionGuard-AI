import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


UPLOAD_DIR = "/var/lib/visionguard/uploads"
DATABASE = "visionguard"


def compose(project: str, *arguments: str, **options):
    return subprocess.run(["docker", "compose", "-p", project, *arguments], check=True, **options)


def database(project: str, *arguments: str, **options):
    return compose(project, "exec", "-T", "postgres", *arguments, **options)


def uploads(project: str, *arguments: str, **options):
    return compose(project, "run", "--rm", "--no-deps", "-T", "api", *arguments, **options)


def require_writers_stopped(project: str):
    active = compose(project, "ps", "--status", "running", "--services", "api", "worker",
                     capture_output=True, text=True).stdout.split()
    if active:
        raise RuntimeError(f"프로젝트 {project}의 API와 작업자를 먼저 정지하세요.")


def backup(project: str, destination: Path):
    require_writers_stopped(project)
    if destination.exists():
        raise FileExistsError(f"새 백업 경로를 지정하세요. {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory) / "backup"
        staging.mkdir()
        with (staging / "inspection.dump").open("wb") as archive:
            database(project, "pg_dump", "-U", DATABASE, "-d", DATABASE, "--format=custom", stdout=archive)
        with (staging / "uploads.tar.gz").open("wb") as archive:
            uploads(project, "tar", "-czf", "-", "-C", UPLOAD_DIR, ".", stdout=archive)
        staging.rename(destination)
    print(f"검사 백업 저장 · {destination}", flush=True)


def restore(project: str, source: Path):
    require_writers_stopped(project)
    dump = source / "inspection.dump"
    archive = source / "uploads.tar.gz"
    for path in (dump, archive):
        if not path.is_file():
            raise FileNotFoundError(path)
    tables = database(
        project, "psql", "-U", DATABASE, "-d", DATABASE, "-XAt", "-v", "ON_ERROR_STOP=1",
        "-c", "SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
              "WHERE n.nspname = 'public'",
        capture_output=True, text=True,
    ).stdout.strip()
    if tables != "0":
        raise RuntimeError("복원 대상 데이터베이스가 비어 있어야 합니다.")
    uploads(
        project, "sh", "-ec", 'test -z "$(find "$1" -mindepth 1 -maxdepth 1 -print -quit)"',
        "sh", UPLOAD_DIR,
    )
    with dump.open("rb") as data:
        database(project, "pg_restore", "--list", stdin=data, stdout=subprocess.DEVNULL)
    with archive.open("rb") as data:
        uploads(project, "tar", "-tzf", "-", stdin=data, stdout=subprocess.DEVNULL)

    with dump.open("rb") as data:
        database(project, "pg_restore", "-U", DATABASE, "-d", DATABASE, "--single-transaction",
                 "--exit-on-error", "--no-owner", "--no-privileges", stdin=data)
    with archive.open("rb") as data:
        uploads(project, "tar", "-xzf", "-", "--no-same-owner", "--no-same-permissions",
                "-C", UPLOAD_DIR, stdin=data)
    print(f"검사 복원 완료 · {project}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compose 검사 DB와 업로드 볼륨을 백업하고 복원합니다.")
    parser.add_argument("operation", choices=("backup", "restore"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--project", required=True, help="Docker Compose 프로젝트 이름")
    args = parser.parse_args()
    try:
        operation = backup if args.operation == "backup" else restore
        operation(args.project, args.directory.resolve())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
