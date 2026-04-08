from typing import List

def data_grader(cleaned: List[dict], expected: List[dict]) -> float:
    # Sort both lists by the data dict
    def sort_key(row: dict):
        return tuple(sorted(row['data'].items()))
    
    cleaned_sorted = sorted(cleaned, key=sort_key)
    expected_sorted = sorted(expected, key=sort_key)
    
    if len(cleaned_sorted) != len(expected_sorted):
        return 0.0
    
    for c, e in zip(cleaned_sorted, expected_sorted):
        if c['data'] != e['data']:
            return 0.0
    return 1.0