from src.preprocessing import run_preprocessing
from src.utils.exceptions import ProjectError


def main() -> None:
    try:
        output_path = run_preprocessing()
    except ProjectError as exc:
        print(f"Preprocessing failed: {exc}")
        raise SystemExit(1) from exc

    print(f"Cleaned dataset saved to: {output_path}")


if __name__ == "__main__":
    main()