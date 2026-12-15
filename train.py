"""CLI script to train Adult Census Income models and save deployment artifacts."""

from src.modeling import MODEL_BUNDLE_PATH, save_bundle, train_and_evaluate_all


def main() -> None:
    """Train all candidate models, print leaderboard, and save joblib bundle."""
    print("Training Adult Census Income models...")
    bundle = train_and_evaluate_all()
    saved_path = save_bundle(bundle, MODEL_BUNDLE_PATH)
    size_mb = saved_path.stat().st_size / (1024 * 1024)
    print(f"\nBundle saved to: {saved_path} ({size_mb:.2f} MB)")
    print(f"Best model: {bundle['best_model_name']}")
    print("\nLeaderboard:")
    print(bundle["leaderboard"].to_string(index=False))


if __name__ == "__main__":
    main()
