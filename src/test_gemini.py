"""Manual Gemini smoke test.

Run with: python -m src.test_gemini
"""

from src.emotion_engine import analyze


def main():
    text = (
        "I have several deadlines approaching. "
        "I feel exhausted and worried about finishing my work."
    )

    result = analyze(text)

    print("\n===== ATHENA GEMINI SMOKE TEST =====")
    print("Analysis completed successfully.")
    print("\nEmotional state:")
    for dimension, score in result["emotional_state"].items():
        print(f"  {dimension}: {score}")

    print(f"\nConfidence: {result['confidence']}")
    print(f"Topics: {result['topics']}")


if __name__ == "__main__":
    main()
