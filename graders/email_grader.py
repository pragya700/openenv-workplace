from typing import Dict

def email_grader(predictions: Dict[int, str], correct: Dict[int, str]) -> float:
    if not predictions:
        return 0.0
    correct_count = 0
    for id, pred in predictions.items():
        if id in correct and pred == correct[id]:
            correct_count += 1
    return correct_count / len(correct) if correct else 0.0