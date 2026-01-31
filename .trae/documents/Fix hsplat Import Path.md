# Resolve "No module named 'hsplat'" Import Error

## 1. Analysis of the Issue
- **Symptom**: `WARNING:load_data:Could not import rasterization_2dgs_wsr from any source: No module named 'hsplat'. Fallback to wrapper.`
- **Root Cause**:
  - The script is running from inside the `hsplat` directory (`D:\paper_code\hsplat-main\hsplat`).
  - When running `python main.py` or `python run_main_gws.py` from this directory, the Python path (`sys.path`) includes the current directory (`.../hsplat`), but NOT the parent directory (`.../hsplat-main`).
  - Therefore, Python does not recognize `hsplat` as a top-level package. `import hsplat` or `from hsplat.cuda._wrapper` fails because it expects `hsplat` to be a subdirectory of something in `sys.path`.
  - Inside `load_data.py`, `cuda` is a sibling directory.

## 2. Solution Plan
1.  **Correct the Import Path in `load_data.py`**:
    - Instead of `from hsplat.cuda._wrapper import ...` (which requires `hsplat` to be in path), use a relative import or an import based on the sibling structure.
    - Since `load_data.py` is in the same package as `cuda` (assuming `hsplat` is treated as a package) or just a directory, and the script execution context matters.
    - If running as a script from `hsplat/`, `cuda` is just `cuda`.
    - **Robust Strategy**: Try both `from hsplat.cuda._wrapper` (package mode) AND `from cuda._wrapper` (script mode/local directory).

2.  **Implementation Details**:
    - Modify `load_data.py` around line 458.
    - Add a nested try-except block:
      1.  Try `from hsplat.cuda._wrapper ...` (already there, failing).
      2.  Except ImportError: Try `from cuda._wrapper ...`.

3.  **Verification**:
    - Run the script again. The warning should be gone.

## 3. Execution
- Edit `hsplat/load_data.py` to fix the import logic.
