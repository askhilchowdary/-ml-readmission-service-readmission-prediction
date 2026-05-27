
# Debugging Diary

## Issue 1
OneHotEncoder failed on unseen categories.

### Fix
Used:
handle_unknown='ignore'

---

## Issue 2
API schema mismatch with training columns.

### Fix
Aligned inference schema with training features.
