# Implement pure Python Fallback for WSR Rasterization

## 1. Context
The user wants to resolve the `rasterization_2dgs_wsr` import failure by appending a pure Python implementation to `hsplat/cuda/_wrapper.py`. This implementation will serve as a fallback when the CUDA extension is not available, allowing the code to run correctly (albeit slower) without fallback warnings or incorrect rendering logic.

## 2. Implementation Steps
1.  **Locate the File**: The target file is `hsplat/cuda/_wrapper.py`.
2.  **Append Code**:
    - Append the provided Python code block to the end of `hsplat/cuda/_wrapper.py`.
    - This code defines `rasterization_2dgs_wsr` and a helper `_eval_sh_wsr_fallback`.
    - It uses standard PyTorch operations (`index_add_`, `clamp`, `exp`) to simulate the Weighted Sum Rendering process described in the paper.
3.  **Update `load_data.py` (Crucial Integration Step)**:
    - Currently, `load_data.py` tries to import `rasterization_2dgs_wsr` from `gsplat.rendering` or `hsplat.rasterize_wsr`.
    - I need to modify `load_data.py` to *also* try importing from `hsplat.cuda._wrapper` if the previous attempts fail.
    - Alternatively, since the user explicitly asked to put it in `_wrapper.py`, I should ensure `load_data.py` looks there.
    - **Wait**, the user's instruction is just to "append the code". But for it to be *used*, `load_data.py` must import it.
    - I will modify `load_data.py` to add `hsplat.cuda._wrapper` to its import fallback chain.

## 3. Verification Plan
- Check if `hsplat/cuda/_wrapper.py` exists and is writable.
- Apply the write operation.
- Modify `load_data.py` to import from the wrapper as a final fallback.
- (Implicit) The user can then run their script and see the warning disappear.

## 4. Note on `rasterize_wsr.py`
- I previously created `hsplat/rasterize_wsr.py`.
- The user's new request effectively provides a *better*, more complete implementation (handling SH evaluation, chunking, etc.) and asks to put it in `_wrapper.py`.
- I will follow the user's instruction to put it in `_wrapper.py`, and I will update `load_data.py` to prefer this one or use it as the definitive local fallback.

## 5. Execution
- **Step 1**: Read `hsplat/cuda/_wrapper.py` to confirm content.
- **Step 2**: Append the code.
- **Step 3**: Update `hsplat/load_data.py` to import `rasterization_2dgs_wsr` from `hsplat.cuda._wrapper` if other imports fail.
