"""
harness.py — Full EvoAgent training loop.

Orchestrates T iterations of:
  1. Propose a new strategy (or use the seed for iteration 0).
  2. Evaluate on the train subset.
  3. Evaluate on the dev split.
  4. Reflect on the results.
  5. Save state to disk.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from datasets import Dataset
from tqdm import tqdm

from src.executor import EvalResult, evaluate, classify_question_type, TokenBudget
from src.model import QwenInference
from src.self_proposer import propose_self
from src.self_reflector import reflect_self
from src.strategy import Strategy, StrategyHistory, StrategyMetadata, make_seed_strategy, CoTFormat

logger = logging.getLogger(__name__)


def select_parent_strategy(
    history: StrategyHistory,
    afo_mode: str,
    afo_prob_best: float = 0.4,
    afo_prob_original: float = 0.3,
    afo_prob_latest: float = 0.3,
) -> Optional[Strategy]:
    """
    Select the parent strategy to mutate based on the Always-From-Original (AFO) mode.

    TODO: Implement the Always-From-Original (AFO) parent selection policy.
    Modes:
    - 'none': Always mutate from the latest strategy in history.
    - 'best': Always mutate from the best strategy (highest dev accuracy) found so far.
    - 'original': Always mutate from the original seed strategy (iteration 0).
    - 'probabilistic': Select from Best, Original, and Latest based on the provided probabilities.
    """
    # --- YOUR CODE HERE ---
    # Delete the raise statement below and replace it with your implementation.
    # raise NotImplementedError("select_parent_strategy() is not implemented yet.")
    
    if not history or not history.strategies:
        return None

    afo_mode = afo_mode.lower()
    
    if afo_mode == "none":
        return history.strategies[-1]

    if afo_mode == "original":
        return history.strategies[0]
    
    if afo_mode == "best":
        best_strat = history.best_strategy()
        return best_strat if best_strat else history.latest_strategy()
        
    if afo_mode == "probabilistic":
        import random
        choices = random.choices(
            ["best", "original", "latest"], 
            weights=[afo_prob_best, afo_prob_original, afo_prob_latest], 
            k=1
        )
        choice = choices[0]
        if choice == "best":
            best_strategy = history.best_strategy() 
            return best_strategy if best_strategy else history.latest_strategy()
        elif choice == "original":
            return history.strategies[0]
        else:
            return history.strategies[-1]
    else:
        print("Unknown:", afo_mode)
        return None


def select_curriculum_dataset(train_dataset: Dataset, iteration: int, train_size: int) -> Dataset:
    """
    Selects the train_subset dynamically based on curriculum learning.
    - Iteration 1: Easiest, shortest reading passages.
    - Iteration 2: Harder "table_op" or multi-step questions.
    - Other iterations (like 0, 3+): Easiest or standard subset.
    """
    rows = list(train_dataset)
    row_details = []
    for r in rows:
        passage = r.get("context") or r.get("article") or r.get("passage") or ""
        gold_program = r.get("answer") or ""
        
        q_type = classify_question_type(gold_program)
        is_hard = q_type in ["table_op", "division"] or ("," in gold_program)
        
        row_details.append({
            "row": r,
            "passage_len": len(passage),
            "is_hard": is_hard
        })

    if iteration == 2:
        # Prioritize rows with harder questions, then sort by passage length descending
        row_details.sort(key=lambda x: (0 if x["is_hard"] else 1, -x["passage_len"]))
    else:
        # Prioritize rows with easier questions, then sort by passage length ascending
        row_details.sort(key=lambda x: (1 if x["is_hard"] else 0, x["passage_len"]))

    selected_rows = [x["row"] for x in row_details[:min(train_size, len(row_details))]]
    return Dataset.from_list(selected_rows)


# ------------------------------ [DEBUG] ---------------------------------------
def run_smoke_test123(
    strategy: Strategy,
    train_dataset: Dataset,
    model: QwenInference,
) -> bool:
    """
    Run the strategy on up to 5 examples to verify structural validity.
    Returns True if it passes, False if it fails.
    """
    
    import traceback
    
    print("\n" + "="*40, flush=True)
    print("=== [DEBUG] BẮT ĐẦU CHẠY SMOKE TEST ===", flush=True)
    print("="*40, flush=True)

    if not train_dataset or len(train_dataset) == 0:
        print("[DEBUG FAIL] Tập train_dataset bị rỗng hoặc None!", flush=True)
        return False
        
    # 1. Select up to 5 examples
    subset_size = min(5, len(train_dataset))
    smoke_subset = Dataset.from_list(list(train_dataset)[:subset_size])
    print(f"[DEBUG] Đã trích xuất {subset_size} câu để test.", flush=True)
    
    # 2. Set model.max_new_tokens dynamically
    original_max_tokens = getattr(model, "max_new_tokens", 1024)
    cot_mode = strategy.cot_format.value if hasattr(strategy.cot_format, "value") else strategy.cot_format
    print(f"[DEBUG] Xuất định dạng strategy: {strategy}", flush=True)
    token_limit = 4096 if str(cot_mode).lower() != "none" else 256
    model.max_new_tokens = token_limit
    print(f"[DEBUG] Định dạng CoT: {cot_mode} | Đặt token_limit = {token_limit}", flush=True)
    
    try:
        # 3. Evaluate the strategy
        print("[DEBUG] Đang gọi hàm evaluate()...", flush=True)
        eval_res = evaluate(strategy, "smoke_subset", smoke_subset, model)
        print("[DEBUG] Hàm evaluate() đã chạy xong thành công.", flush=True)
        
        if not eval_res or not hasattr(eval_res, 'per_question') or not eval_res.per_question:
            print("[DEBUG FAIL] Biến eval_res hoặc eval_res.per_question không chứa dữ liệu!", flush=True)
            return False
            
        # 4. Check that at least one predicted answer is not None
        print("[DEBUG] Kiểm tra kết quả trích xuất câu trả lời (predicted_answer):", flush=True)
        for idx, r in enumerate(eval_res.per_question):
            p_ans = getattr(r, 'predicted_answer', None)
            print(f"   -> Câu {idx}: predicted_answer = {p_ans}", flush=True)
            
        has_valid_extraction = any(getattr(r, 'predicted_answer', None) is not None for r in eval_res.per_question)
        if not has_valid_extraction:
            print("[DEBUG FAIL] Thất bại bước 4: Tất cả các câu trả lời trích xuất đều là None!", flush=True)
            return False
            
        # 5. Check average output tokens generated per question
        # Tự động dò tìm thuộc tính token để tránh lỗi AttributeError nguy hiểm
        first_r = eval_res.per_question[0]
        print(f"[DEBUG] Thuộc tính thực tế có trong kết quả: {dir(first_r)}", flush=True)
        
        total_tokens = 0
        for r in eval_res.per_question:
            if hasattr(r, 'output_tokens'):
                total_tokens += r.output_tokens
            elif hasattr(eval_res, 'total_output_tokens'):
                total_tokens = eval_res.total_output_tokens
                break
            else:
                # Phương án dự phòng cuối cùng nếu hệ thống chấm bài dùng tên biến khác
                raw_out = getattr(r, 'raw_output', "")
                total_tokens += len(raw_out.split())  # Đếm tạm số từ (word count) làm token ước lượng
                
        avg_tokens = total_tokens / len(eval_res.per_question)
        print(f"[DEBUG] Tính toán token: avg_tokens = {avg_tokens:.1f} | Ngưỡng 90% = {0.9 * token_limit:.1f}", flush=True)
        
        if avg_tokens > 0.9 * token_limit:
            print(f"[DEBUG FAIL] Thất bại bước 5: Số token trung bình ({avg_tokens:.1f}) vượt quá 90% giới hạn ({token_limit})!", flush=True)
            return False
            
        print("=== [DEBUG SUCCESS] PHẦN SMOKE TEST ĐÃ ĐẠT CHUẨN! ===", flush=True)
        return True
        
    except Exception as e:
        print("\n[DEBUG CRASH] Phát hiện ngoại lệ (Exception) gây sập ngầm bên trong smoke test!", flush=True)
        traceback.print_exc()  # In trực tiếp toàn bộ hành trình lỗi lên màn hình Modal
        return False
    finally:
        # 6. Restore model.max_new_tokens
        model.max_new_tokens = original_max_tokens

# ------------------------------------------------------------------------------------------------------------------

def run_smoke_test2(
    strategy: Strategy,
    train_dataset: Dataset,
    model: QwenInference,
) -> bool:
    """
    Run the strategy on up to 5 examples to verify structural validity.
    Returns True if it passes, False if it fails.

    TODO: Implement the pre-flight smoke test.
    Steps:
      1. Select up to 5 examples from train_dataset.
      2. Temporarily set model.max_new_tokens based on strategy.cot_format (4096 if CoT, 256 if direct).
      3. Evaluate the strategy on this subset using evaluate().
      4. Check that at least one predicted answer is not None (i.e. program extraction succeeded).
      5. Check that average output tokens generated per question does not exceed 90% of the token limit 
         (to prevent infinite looping/truncation).
      6. Return True if valid, False otherwise. Make sure to restore model.max_new_tokens at the end.
    """
    # --- YOUR CODE HERE ---
    
    # 5 examples
    sample_data = train_dataset.shuffle(seed=42).select(range(min(5, len(train_dataset))))
    cot_format = strategy.cot_format
    original_max_tokens = model.max_new_tokens
    
    # set max new token
    model.max_new_tokens = 4096 if strategy.cot_format != CoTFormat.NONE else 256
    print(f"strategy.cot_format: {cot_format} | max_new_tokens: {model.max_new_tokens}")
    evaluate_res = evaluate(
        strategy,
        split='smoke_test',
        dataset=sample_data,
        model=model
    )
    print(f"evaluate results: {evaluate_res}")
    
    # check predicted ans
    valid_pred = any(res.predicted_answer is not None for res in evaluate_res.per_question)
    
    # check avg token not exceed 90% max token
    avg_output_tokens = evaluate_res.total_output_tokens / len(evaluate_res.per_question) if evaluate_res.per_question else 0
    are_tokens_within_limit = avg_output_tokens <= 0.9 * model.max_new_tokens
    
    # restore origin max token
    model.max_new_tokens = original_max_tokens
    
    return valid_pred and are_tokens_within_limit


def run_smoke_test(
    strategy: Strategy,
    train_dataset: Dataset,
    model    
) -> bool:
    """
    Run the strategy on up to 5 examples to verify structural validity.
    Returns True if it passes, False if it fails.

    TODO: Implement the pre-flight smoke test.
    Steps:
        1. Select up to 5 examples from train_dataset.
        2. Temporarily set model.max_new_tokens based on strategy.cot_format (4096 if CoT, 256 if direct).
        3. Evaluate the strategy on this subset using evaluate().
        4. Check that at least one predicted answer is not None (i.e. program extraction succeeded).
        5. Check that average output tokens generated per question does not exceed 90% of the token limit 
            (to prevent infinite looping/truncation).
        6. Return True if valid, False otherwise. Make sure to restore model.max_new_tokens at the end.
    """
    # --- YOUR CODE HERE ---
    
    # get 5 examples
    sample_data = train_dataset.shuffle(seed=42).select(range(min(5, len(train_dataset))))
    cot_format = strategy.cot_format
    original_max_tokens = model.max_new_tokens
    
    # set max new token if CoT=4096 or None=256
    model.max_new_tokens = 4096 if strategy.cot_format != CoTFormat.NONE else 256
    print(f"cot_format: {cot_format} | max_new_tokens: {model.max_new_tokens}")
    
    try:
        evaluate_results = evaluate(
            strategy,
            split='smoke_test',
            dataset=sample_data,
            model=model
        )
    except Exception as exc: # debug
        logger.warning("[FAIL] smoke test crashed: %s", exc)
        return False
    finally:
        model.max_new_tokens = original_max_tokens
    
    # check predicted ans at least 1 is not None
    num_extracted = (1 for res in evaluate_results.per_question if res.predicted_answer is not None)
    if num_extracted == 0:
        logger.warning("[FAIL] no valid program")
        return False
    
    # check avg token not exceed 90% max token
    avg_output_tokens = evaluate_results.total_output_tokens / len(evaluate_results.per_question) if evaluate_results.per_question else 0
    are_tokens_within_limit = avg_output_tokens <= 0.9 * model.max_new_tokens
    
    if not are_tokens_within_limit:
        logger.warning(
            "[FAIL] avg output tokens %.1f >= 90%% of limit %d ",
            avg_output_tokens, model.max_new_tokens,
        )
        return False
    
    logger.info(
        "[PASS] %d/%d programs extracted, avg output tokens %.1f",
        num_extracted, len(evaluate_results.per_question), avg_output_tokens
    )
    
    return True

def run_evoagent123(
    T: int,
    train_dataset: Dataset,
    dev_dataset: Dataset,
    model: QwenInference,
    output_dir: Path,
    train_size: int = 100,
    resume_from: Optional[Path] = None,
    early_stop_accuracy: float = 1.0,
    afo_mode: str = "probabilistic",
    afo_prob_best: float = 0.4,
    afo_afo_prob_original: float = 0.3,
    afo_prob_latest: float = 0.3,
    progressive_reflections: bool = True,
    use_curriculum: bool = False,
) -> StrategyHistory:
    """
    Run the EvoAgent loop for up to T iterations.

    TODO: Implement the EvoAgent optimization loop.
    For each iteration (from start_iteration up to T-1):
      1. Propose strategy:
         - Iteration 0: Use make_seed_strategy()
         - Iterations > 0: Mutate from a parent selected via select_parent_strategy().
           Try proposing up to 3 times, validating each using run_smoke_test().
      2. Set model.max_new_tokens dynamically (4096 if CoT, 256 if direct).
      3. Evaluate on train subset (curriculum or slice) and dev split.
      4. Accumulate token usage in TokenBudget.
      5. Reflect on errors (except on the last iteration T-1).
      6. Append/save strategies, evaluations, and reflections to the history file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / "history.jsonl"
    history = StrategyHistory(history_path)

    if resume_from is not None:
        history.path = Path(resume_from)
        history.load()
        logger.info("Resumed from %s — %d strategies in history.", resume_from, len(history))
    elif history_path.exists():
        history.load()
        logger.info("Auto-resumed from %s — %d strategies in history.", history_path, len(history))

    budget = TokenBudget()
    start_iteration = len(history.strategies)

    if start_iteration >= T:
        logger.info("History already has %d strategies (T=%d). Nothing to do.", start_iteration, T)
        return history

    logger.info("Starting EvoAgent loop. Iterations %d–%d (T=%d).", start_iteration, T - 1, T)

    # --- YOUR CODE HERE ---
    # Delete the raise statement below and replace it with your implementation.
    #raise NotImplementedError("run_evoagent() is not implemented yet.")
    
    start_time = time.time()
    for i in tqdm(range(start_iteration, T)):
        logger.info("="*30, f"ITERATION {i} / {T - 1}", "="*30)
        
        parent_strategy = None
        meta_tokens = 0
        # Propose strategy
        if i == 0:
            logger.info("Iteration 0: Creating seed strategy...")
            strategy = make_seed_strategy()
        else:
            # parent strategy
            parent_strategy = select_parent_strategy(
                history, afo_mode, afo_prob_best, afo_afo_prob_original, afo_prob_latest
            )
            parent_id = parent_strategy.id if parent_strategy else None
            
            logger.info(f"Proposing new strategy (Parent: {parent_id[:8] if parent_id else 'None'})...")
            
            # validate 3 times propose strategy
            proposed_strategy = None
            for attempt in range(3):
                try:
                    cand_strat, meta_tokens = propose_self(
                        history, 
                        model, 
                        parent_strategy_id=parent_id, 
                        train_dataset=train_dataset
                    )
                    
                    if run_smoke_test(cand_strat, train_dataset, model):
                        proposed_strategy = cand_strat
                        logger.info(f"[PASS] Smoke test passed on attempt {attempt+1}.")
                        break
                    else:
                        logger.warning(f"[FAIL] Smoke test failed on attempt {attempt+1}.")
                except Exception as e:
                    logger.error(f"[PROPOSAL FAILED] Proposal attempt {attempt+1} failed: {e}")
            
            if proposed_strategy is None:
                logger.warning("All proposal attempts failed. Falling back to parent strategy.")
                strategy = parent_strategy if parent_strategy else make_seed_strategy()
                strategy.metadata = StrategyMetadata(iteration=i)
            else:
                strategy = proposed_strategy

        # max_new_tokens
        model.max_new_tokens = 4096 if strategy.cot_format != CoTFormat.NONE else 256
        
        # evaluate on train and dev
        if use_curriculum:
            train_subset = select_curriculum_dataset(train_dataset, i, train_size)
        else:
            #train_subset = Dataset.from_list(list(train_dataset)[:train_size])
            train_subset = train_dataset.select(range(min(train_size, len(train_dataset))))
            
        # train
        logger.info("Evaluating on Train subset")
        train_result = evaluate(strategy, "train", train_subset, model)

        # dev
        logger.info("Evaluating on Dev subset...")
        dev_result = evaluate(strategy, "dev", dev_dataset, model)

        # token usage TokenBudget
        budget.add_eval(train_result)
        budget.add_eval(dev_result)
        budget.add_meta(meta_tokens)
        
        # reflect on errors (except T-1).
        reflection = None
        reflection_tokens = 0
        if i < T - 1:
            reflection, reflection_tokens = reflect_self(
                strategy, 
                train_result, 
                model, 
                max_retries=5, 
                progressive=progressive_reflections
            )
            budget.add_meta(reflection_tokens)
         
        # update metadata 
        qwen_cost = train_result.total_input_tokens + train_result.total_output_tokens + \
                dev_result.total_input_tokens + dev_result.total_output_tokens        
                
        claude_cost = meta_tokens + reflection_tokens
        strategy.metadata = StrategyMetadata(
            dev_accuracy=dev_result.accuracy,
            train_accuracy=train_result.accuracy,
            parent_id=parent_strategy.id if i > 0 and parent_strategy is not None else None,
            iteration=i,
            token_cost_claude=claude_cost,
            token_cost_qwen=qwen_cost,
            extra={}
        )

        logger.info(f"Train Acc: {train_result.accuracy:.3f} | Dev Acc: {dev_result.accuracy:.3f}")

        # save
        history.append_strategy(strategy)
        if reflection is not None:
            history.append_reflection(reflection)
            _save_reflection_json(reflection, output_dir, i)
        _save_strategy_json(strategy, output_dir, i)
        _save_eval_result(train_result, output_dir, i, "train")
        _save_eval_result(dev_result, output_dir, i, "dev")

        # early stopping
        if dev_result.accuracy >= early_stop_accuracy:
            logger.info(f"Early stopping triggered! Dev accuracy {dev_result.accuracy:.3f} >= {early_stop_accuracy}")
            elapsed = time.time() - start_time
            logger.info(f"Iteration {i} completed in {elapsed:.1f}s.")
            break

        elapsed = time.time() - start_time
        logger.info(f"Iteration {i} completed in {elapsed:.1f}s.")
    
    # history        
    _print_leaderboard(history)
    logger.info("Token budget: %s", budget.summary())
    
    return history

# -----------------------------------------------------------------------

def run_evoagent(
    T: int,
    train_dataset: Dataset,
    dev_dataset: Dataset,
    model: QwenInference,
    output_dir: Path,
    train_size: int = 100,
    resume_from: Optional[Path] = None,
    early_stop_accuracy: float = 1.0,
    afo_mode: str = "probabilistic",
    afo_prob_best: float = 0.4,
    afo_prob_original: float = 0.3,
    afo_prob_latest: float = 0.3,
    progressive_reflections: bool = True,
    use_curriculum: bool = False,
) -> StrategyHistory:
    """
    Run the EvoAgent loop for up to T iterations.

    TODO: Implement the EvoAgent optimization loop.
    For each iteration (from start_iteration up to T-1):
      1. Propose strategy:
         - Iteration 0: Use make_seed_strategy()
         - Iterations > 0: Mutate from a parent selected via select_parent_strategy().
           Try proposing up to 3 times, validating each using run_smoke_test().
      2. Set model.max_new_tokens dynamically (4096 if CoT, 256 if direct).
      3. Evaluate on train subset (curriculum or slice) and dev split.
      4. Accumulate token usage in TokenBudget.
      5. Reflect on errors (except on the last iteration T-1).
      6. Append/save strategies, evaluations, and reflections to the history file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / "history.jsonl"
    history = StrategyHistory(history_path)

    if resume_from is not None:
        history.path = Path(resume_from)
        history.load()
        logger.info("Resumed from %s — %d strategies in history.", resume_from, len(history))
    elif history_path.exists():
        history.load()
        logger.info("Auto-resumed from %s — %d strategies in history.", history_path, len(history))

    budget = TokenBudget()
    start_iteration = len(history.strategies)

    if start_iteration >= T:
        logger.info("History already has %d strategies (T=%d). Nothing to do.", start_iteration, T)
        return history

    logger.info("Starting EvoAgent loop. Iterations %d–%d (T=%d).", start_iteration, T - 1, T)

    # --- YOUR CODE HERE ---
    
    for i in tqdm(range(start_iteration, T)): # better
        i_start = time.time()
        is_last_iter = i == T - 1

        logger.info("=== inter %d/%d ===", i, T - 1)
        
        propose_tokens = 0
    
        # 1 get strategy
        if i == 0: 
            logger.info("make seed strategy")
            strategy = make_seed_strategy()
        else:
            logger.info("mutate from parent strategy")
            parent = select_parent_strategy(
                history,
                afo_mode=afo_mode,
                afo_prob_best=afo_prob_best,
                afo_prob_original=afo_prob_original,
                afo_prob_latest=afo_prob_latest,
            )
            logger.info(
                "->     parent (%s): %s", afo_mode, parent.id[:8] if parent else "None"
            )
            
            # validate proposing 3 times
            strategy = None
            last_candidate = None
            for attempt in range(1, 4):
                candidate, tokens = propose_self(
                    history,
                    model,
                    max_retries=3,
                    parent_strategy_id=parent.id if parent else None,
                    train_dataset=train_dataset,
                )
                # add tokens each time proposing
                propose_tokens += tokens
                last_candidate = candidate
                if run_smoke_test(candidate, train_dataset, model):
                    logger.warning("[PASS SMOKE TEST] attempt %d/3", attempt)
                    strategy = candidate
                    break
                logger.warning("[FAIL SMOKE TEST] attempt %d/3 -> re-proposing", attempt)
            if strategy is None:
                logger.warning("[FAIL] all attempts -> get last strategy")
                strategy = last_candidate # keeps evolving instead of stalling.
        
        # 2 set max tokens for CoT=4096 or None=256
        model.max_new_tokens = 4096 if strategy.cot_format != CoTFormat.NONE else 256
        
        # 3 evaluate on train and dev subset
        if use_curriculum:
            train_subset = select_curriculum_dataset(train_dataset, i, train_size)
        else:
            train_subset = train_dataset.select(
                range(min(train_size, len(train_dataset)))
            )
            
        history.append_strategy(strategy)
        _save_strategy_json(strategy, output_dir, i)

        train_result = evaluate(strategy, "train", train_subset, model)
        dev_result = evaluate(strategy, "dev", dev_dataset, model)
        _save_eval_result(train_result, output_dir, i, "train")
        _save_eval_result(dev_result, output_dir, i, "dev")
        
        logger.info(f"Train accuracy: {train_result.accuracy:.3f} | Dev accuracy: {dev_result.accuracy:.3f}")
        
        # 4 reflect on errors
        reflect_tokens = 0
        if not is_last_iter:
            reflection, reflect_tokens = reflect_self(
                strategy,
                dev_result,
                model,
                progressive=progressive_reflections,
            )
            history.append_reflection(reflection)
            _save_reflection_json(reflection, output_dir, i)
            
        # 5 token counting and save 
        budget.add_eval(train_result)
        budget.add_eval(dev_result)
        budget.add_meta(propose_tokens + reflect_tokens)
        
        qwen_cost = (
            train_result.total_input_tokens
            + train_result.total_output_tokens
            + dev_result.total_input_tokens
            + dev_result.total_output_tokens
        )
        meta_cost = propose_tokens + reflect_tokens
        
        # update metadata and report
        strategy.metadata = StrategyMetadata(
            iteration=i,
            parent_id=parent.id if i > 0 and parent is not None else None,
            dev_accuracy=dev_result.accuracy,
            train_accuracy=train_result.accuracy,
            token_cost_claude=meta_cost,
            token_cost_qwen=qwen_cost
        )
        history.update_strategy_metadata(strategy.id, strategy.metadata)
        
        logger.info(
            "[DONE] iter %d: %.1fs -- %s",
            i,
            time.time() - i_start,
            budget.summary(),
        )
        
        _print_leaderboard(history)

        if dev_result.accuracy >= early_stop_accuracy:
            logger.info(
                "[EARLY STOPPING]: dev accuracy %.3f >= %.3f.",
                dev_result.accuracy,
                early_stop_accuracy,
            )
            break

    return history


# ------------------------------------------------------------------
# Internal Helpers for saving results
# ------------------------------------------------------------------

def _save_strategy_json(strategy: Strategy, output_dir: Path, iteration: int) -> None:
    path = output_dir / f"iter_{iteration:03d}_strategy.json"
    path.write_text(strategy.to_json(), encoding="utf-8")


def _save_eval_result(
    result: EvalResult,
    output_dir: Path,
    iteration: int,
    tag: str,
) -> None:
    import json
    path = output_dir / f"iter_{iteration:03d}_eval_{tag}.json"
    data = result.to_dict()
    data["per_question"] = [
        {
            "question_id": r.question_id,
            "question": r.question,
            "gold_answer": r.gold_answer,
            "gold_val": r.gold_val,
            "predicted_answer": r.predicted_answer,
            "predicted_val": r.predicted_val,
            "is_correct": r.is_correct,
            "question_type": r.question_type,
            "raw_output": r.raw_output,
        }
        for r in result.per_question
    ]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_reflection_json(reflection, output_dir: Path, iteration: int) -> None:
    import json
    path = output_dir / f"iter_{iteration:03d}_reflection.json"
    path.write_text(
        json.dumps(reflection.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _print_leaderboard(history: StrategyHistory) -> None:
    rows = history.summary_table()
    if not rows:
        return
    header = f"{'Iter':>4}  {'ID':>8}  {'CoT':>10}  {'Dev Acc':>8}  {'Train Acc':>9}  {'Meta tok':>10}  {'Qwen tok':>8}"
    logger.info("Leaderboard:\n%s", header)
    for r in rows:
        dev = f"{r['dev_accuracy']:.3f}" if r["dev_accuracy"] is not None else "  —  "
        train = f"{r['train_accuracy']:.3f}" if r["train_accuracy"] is not None else "  —  "
        logger.info(
            "  %4d  %8s  %10s  %8s  %9s  %10d  %8d",
            r["iteration"],
            r["id"],
            r["cot_format"],
            dev,
            train,
            r["meta_tokens"],
            r["qwen_tokens"],
        )
