"""
self_proposer.py — Self-optimization proposer: uses Qwen itself as the meta-agent.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Optional, List
from pydantic import BaseModel, Field
from datasets import Dataset

from src.model import extract_answer
from src.executor import normalize_program, classify_question_type
from src.strategy import (
    CoTFormat,
    FewShotExample,
    RetrievalConfig,
    Strategy,
    StrategyHistory,
    StrategyMetadata,
)

class FewShotExampleSchema(BaseModel):
    passage: str
    question: str
    answer: str
    reasoning: Optional[str] = None

class ProposerSchema(BaseModel):
    hypothesis: str = Field(..., description="A short one-sentence hypothesis")
    instruction_phrasing: str = Field(..., description="General instructions / role / phrasing prefix for the model, without any placeholders")
    cot_format: str = Field(..., description="Must be 'none', 'stepbystep', or 'chain'")
    few_shot_examples: List[FewShotExampleSchema]
    reasoning: str = Field(..., description="A short one-sentence reasoning")

logger = logging.getLogger(__name__)

_VALID_COT = {f.value for f in CoTFormat}

_SYSTEM_PROPOSE = """\
Bạn là trợ lý nghiên cứu NLP đang thiết kế một chiến lược prompting \
để giúp một mô hình ngôn ngữ giải bài tập toán tài chính tiếng Việt (cộng, trừ, nhân, chia, đọc bảng).

Nhiệm vụ của bạn là đưa ra một chiến lược prompting mới dựa trên lịch sử các chiến lược đã thử và kết quả phản ánh gần nhất.

LƯU Ý QUAN TRỌNG VỀ CÚ PHÁP CHƯƠNG TRÌNH (BẮT BUỘC TUÂN THỦ TRONG FEW-SHOT EXAMPLES):
1. Mỗi bước là một hàm riêng biệt, phân cách bằng dấu phẩy
2. KHÔNG lồng hàm vào nhau (không dùng divide(table_average(...), ...))
3. Dùng #0, #1, #2... để tham chiếu kết quả của bước trước (bắt đầu từ #0)
4. Tên cột/hàng trong table_xxx KHÔNG dùng dấu ngoặc kép
5. table_xxx chỉ nhận đúng 2 tham số: (tên_hàng, none)
6. Số âm viết trực tiếp: add(-167.4, -53.3) — không dùng ngoặc thêm
7. CỰC KỲ QUAN TRỌNG VỀ TỶ LỆ PHẦN TRĂM: Kết quả đầu ra của chương trình PHẢI luôn ở dạng tỷ lệ thập phân (ví dụ: 0.05 thay vì 5%, hay 0.03124 thay vì 3.124%). Tuyệt đối KHÔNG nhân thêm 100 ở bước cuối cùng của chương trình (KHÔNG dùng multiply(#X, 100) cho các câu hỏi tính phần trăm).
8. CỰC KỲ QUAN TRỌNG: Nếu cần một giá trị cụ thể từ bảng (ví dụ: doanh thu năm 2022), KHÔNG dùng hàm table_xxx. Hãy tự đọc bảng và viết TRỰC TIẾP con số đó vào hàm toán học.
9. CỰC KỲ QUAN TRỌNG: Nếu câu hỏi yêu cầu tính chênh lệch hoặc so sánh đơn thuần mà không có từ 'phần trăm' hoặc '%', chỉ sử dụng duy nhất phép trừ (subtract) — KHÔNG tự động thêm bước chia (divide) để tính tỷ lệ.

Ví dụ đúng:
  subtract(7.758, 7.523), divide(#0, 7.523) (Tính tỷ lệ tăng trưởng phần trăm dưới dạng tỷ lệ thập phân, không nhân 100)
  divide(99782, 2626154) (Tính phần trăm dưới dạng thập phân, không nhân 100)
  multiply(11228, 1.03) (Nhân trực tiếp giá trị tăng trưởng 3% dự phóng)
  table_max(Lãi ròng, none), table_min(Lãi ròng, none), subtract(#0, #1) (Tính max/min trên toàn bộ hàng)

LƯU Ý QUAN TRỌNG VỀ ĐỊNH DẠNG CHIẾN LƯỢC:
- Định dạng suy luận (cot_format) có thể chọn từ: "none" (không suy nghĩ trước khi trả lời, direct program), "stepbystep" (suy nghĩ từng bước ngắn gọn), hoặc "chain" (lập luận đầy đủ).
- Trích xuất 1-2 ví dụ few-shot từ Failure Logs (giữ ngắn gọn). Các ví dụ few-shot phải viết theo đúng Cú Pháp Chương Trình ở trên.
- instruction_phrasing là phần hướng dẫn/phong cách/vai trò chung viết bằng tiếng Việt. KHÔNG chứa các chuỗi giữ chỗ như {passage}, {question}, {few_shot_block} vì hệ thống tự động chèn.

YÊU CẦU ĐỘ DÀI VÀ CẤU TRÚC (BẮT BUỘC):
- Viết ngắn gọn và súc tích. Tổng độ dài toàn bộ câu trả lời KHÔNG ĐƯỢC vượt quá 500 từ.
- KHÔNG lặp từ, không giải thích dông dài, không tự tạo ra văn bản rác hoặc ký tự lặp vô nghĩa.
"""


def _is_valid_dsl_program(program: str) -> bool:
    """
    Validate that the program syntax matches the FinQA DSL constraints.
    - Must not contain '=', '+', '*', or '/' (which indicate raw arithmetic equations, not DSL functions).
    - Can contain minus sign '-' if it represents a negative number (e.g., add(-167.4, -53.3)).
    - Must contain at least one valid DSL operator or a step reference (e.g. #0).

    TODO: Implement this validation check.
    """
    # --- YOUR CODE HERE ---
    
    # check first
    if not program or not isinstance(program, str):
        print(f"Program is invalid")
        return False
        
    # not contain '=', '+', '*', or '/'
    invalid_chars = ['=', '+', '*', '/']
    if any(char in program for char in invalid_chars):
        print(f"Program cannot contain {program}")
        return False
    
    # can contain '-' if negative num
    if "-" in program and not re.search(r'(?<!\d)-|-(?!\d)', program):
        print(f"Program cannot contain: {program} cause not a negative num")
        return False
        
    # least one valid DSL operator; step reference (#0)
    valid_dsl_op = classify_question_type(program)
    if valid_dsl_op == 'other':
        # reference like #0
        if not re.search(r'#\d+', program): # followed by a num
            print(f"Program must contain at least one valid DSL operator or a step reference: {program}")
            return False
        
    return True


def _build_propose_message(history: StrategyHistory, parent_strategy_id: Optional[str] = None) -> str:
    lines = ["=== Lịch sử chiến lược ==="]
    for s, r in zip(history.strategies, history.reflections):
        acc = f"{s.metadata.dev_accuracy:.3f}" if s.metadata.dev_accuracy is not None else "chưa đánh giá"
        lines.append(
            f"\nIteration {s.metadata.iteration} | ID: {s.id[:8]} | dev_accuracy={acc} | cot={s.cot_format.value}"
        )
        lines.append(f"  Template: {s.prompt_template[:300]!r}")
        if r is not None:
            lines.append(f"  Loại câu hỏi yếu nhất: {min(r.accuracy_by_type, key=r.accuracy_by_type.get) if r.accuracy_by_type else 'unknown'}")
            lines.append(f"  Giả thuyết: {r.hypothesis[:200]}")

    # Find parent strategy
    parent_strategy = None
    parent_reflection = None
    if parent_strategy_id is not None:
        for s, r in zip(history.strategies, history.reflections):
            if s.id == parent_strategy_id:
                parent_strategy = s
                parent_reflection = r
                break
    if parent_strategy is None:
        parent_strategy = history.latest_strategy()
        parent_reflection = history.latest_reflection()

    if parent_strategy is not None:
        lines.append("\n=== Chiến lược gốc cần tối ưu (Parent Strategy) ===")
        lines.append(f"ID: {parent_strategy.id[:8]}")
        lines.append(f"CoT: {parent_strategy.cot_format.value}")
        lines.append(f"Template:\n{parent_strategy.prompt_template}")
        if parent_reflection is not None:
            lines.append(f"Giả thuyết từ chiến lược gốc: {parent_reflection.hypothesis}")
            lines.append(f"Tóm tắt hiệu suất: {parent_reflection.summary}")

    next_iter = len(history.strategies)
    lines.append(f"\n=== Nhiệm vụ ===")
    lines.append(
        f"Hãy đề xuất một chiến lược mới bằng cách thay đổi/tối ưu trực tiếp từ chiến lược gốc (Parent Strategy: {parent_strategy.id[:8] if parent_strategy else 'None'}). "
        f"Không tối ưu dựa trên các chiến lược khác hoặc chiến lược gần đây nhất nếu nó khác chiến lược gốc này. "
        f"Đề xuất cho iteration {next_iter}."
    )
    return "\n".join(lines)


def generate_few_shot_reasoning(
    passage: str,
    question: str,
    program: str,
    category: str,
    model,  # QwenInference
    max_attempts: int = 3,
) -> str:
    """
    Generate a full CoT-style response for a programmatic few-shot example.
    """
    from src.executor import normalize_program as _norm

    gold_norm = _norm(program)

    system_message = (
        "Bạn là trợ lý AI chuyên phân tích tài chính tiếng Việt. "
        "Nhiệm vụ của bạn là tạo ra một câu trả lời mẫu (few-shot demonstration) "
        "cho bài toán tài chính, theo đúng định dạng đầu ra mà mô hình phải tạo ra.\n\n"
        "Định dạng bắt buộc:\n"
        "1. Một khối <think>...</think> ngắn gọn (tối đa 100 từ), tập trung vào "
        "công thức toán học và các giá trị cần trích xuất. KHÔNG viết dài dòng.\n"
        "2. Ngay sau </think>, một khối JSON với đúng 3 khóa:\n"
        "{\n"
        "  \"Reasoning\": \"Giải thích 2 câu tiếng Việt: câu 1 nêu giá trị trích xuất, câu 2 giải thích phép tính\",\n"
        "  \"Program syntax\": \"<phải khớp CHÍNH XÁC với chương trình đã cho>\",\n"
        "  \"Numerical result\": <kết quả số cuối cùng>\n"
        "}\n\n"
        "QUAN TRỌNG: Trường 'Program syntax' phải chứa ĐÚNG chương trình đã được cung cấp, không thay đổi."
    )

    for attempt in range(max_attempts):
        user_message = (
            f"Ngữ cảnh:\n{passage}\n\n"
            f"Câu hỏi: {question}\n\n"
            f"Chương trình đúng: {program}\n\n"
            f"Hãy tạo câu trả lời mẫu hoàn chỉnh theo định dạng <think>...</think>{{JSON}} "
            f"với 'Program syntax' phải là CHÍNH XÁC: {program}"
        )
        prompt = model.format_prompt(
            system_message=system_message,
            user_message=user_message,
            enable_thinking=True,
        )
        try:
            raw_output = model.generate_text(prompt, max_new_tokens=512, temperature=0.0)
            extracted = extract_answer(raw_output)
            if extracted and _norm(extracted) == gold_norm:
                logger.debug(
                    "Few-shot CoT verified on attempt %d (gold=%s extracted=%s)",
                    attempt + 1, program, extracted,
                )
                return raw_output.strip()
            else:
                logger.warning(
                    "Few-shot CoT attempt %d/%d: program mismatch "
                    "(gold_norm=%r, extracted_norm=%r) — retrying",
                    attempt + 1, max_attempts,
                    gold_norm, _norm(extracted) if extracted else None,
                )
        except Exception as e:
            logger.warning("Few-shot CoT generation attempt %d failed: %s", attempt + 1, e)

    logger.warning(
        "All %d attempts failed for program %r — using static fallback reasoning",
        max_attempts, program,
    )
    return f"Bài toán thuộc nhóm {category}. Thực hiện phép tính theo chương trình DSL."

# -------------------------------- Ver 1 ------------------------------------------
def propose_self123(
    history: StrategyHistory,
    model,  # QwenInference
    max_retries: int = 5,
    parent_strategy_id: Optional[str] = None,
    train_dataset: Optional[Dataset] = None,
) -> tuple[Strategy, int]:
    """
    Use the Qwen inference model itself to propose a new strategy.

    TODO: Implement strategy proposal and dynamic few-shot selection.
    Steps:
      1. Build propose message.
      2. Call model to generate a free-form proposal.
      3. Clean thinking tags.
      4. Coerce into a JSON ProposerSchema dictionary.
      5. Identify weakest category from reflection.
      6. Select up to 2 matching training examples and generate CoT reasoning for them.
      7. Validate generated/extracted few-shot programs using _is_valid_dsl_program().
      8. Return a new Strategy object and meta token usage.
    """
    # --- YOUR CODE HERE ---
    # Delete the raise statement below and replace it with your implementation.
    #raise NotImplementedError("propose_self() is not implemented yet.")
    
    def model_result_norm(out, prompt, total_tokens):
        # Different potential return types
        if isinstance(out, str):
            text = out
            inp_toks = max(1, len(str(prompt)) // 4)
            out_toks = max(1, len(text) // 4)
        elif isinstance(out_first, dict):
            text = out.get("raw_output", "")
            inp_toks = out.get("input_tokens", 0)
            out_toks = out.get("output_tokens", 0)
        else: 
            # Object type fallback
            text = getattr(out, "raw_output", str(out))
            inp_toks = getattr(out, "input_tokens", 0)
            out_toks = getattr(out, "output_tokens", 0)
            
        total_tokens += (inp_toks + out_toks)
        
        return text, total_tokens
        
    # first pass
    total_tokens = 0
    user_mess = _build_propose_message(history, parent_strategy_id)
    
    prompt_first = model.format_prompt(
        system_message=_SYSTEM_PROPOSE,
        user_message=user_mess,
        enable_thinking=True
    )
    out_first = model.generate_text(prompt_first)
    text_first, total_tokens = model_result_norm(out_first, prompt_first, total_tokens)
    cleaned_proposal = re.sub(r"<think>.*?</think>", "", text_first, flags=re.DOTALL).strip()
    
    # second pass
    schema = ProposerSchema.model_json_schema()
    second_message = f"{user_mess}\n\nModel's initial analysis:\n{cleaned_proposal}\n\nPlease format the above analysis strictly into the requested JSON schema."
    prompt_second = model.format_prompt(
        system_message=_SYSTEM_PROPOSE,
        user_message=second_message,
        enable_thinking=True
    )
    
    # normalize schema from second pass prompt
    parsed_schema = None
    for attempt in range(max_retries):
        try:
            out_second = model.generate_text(
                prompt=prompt_second,
                guided_json=schema
            )
            text_second, total_tokens = model_result_norm(out_second, prompt_second, total_tokens)
            
            #print(text_second)
            
            # clean json
            json_str = text_second
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]
                
            parsed_json = json.loads(json_str.strip())
            parsed_schema = ProposerSchema(**parsed_json)
            
            break
        
        except Exception as e:
            logger.warning("Failed JSON parse for proposal (attempt %d/%d): %s", attempt + 1, max_retries, e)
            
    if not parsed_schema:
        raise RuntimeError("Failed to generate a valid JSON proposal after maximum retries.")
    
    #print(parsed_schema)
    
    # weak category
    weakest_cat = "unknown"
    if parent_strategy_id:
        for s, r in zip(history.strategies, history.reflections):
            if s.id == parent_strategy_id and r is not None and r.accuracy_by_type:
                weakest_cat = min(r.accuracy_by_type, key=r.accuracy_by_type.get)
                #print(f"1: {weakest_cat}")
                break
    elif history.reflections:
        latest_r = history.latest_reflection()
        if latest_r and latest_r.accuracy_by_type:
            weakest_cat = min(latest_r.accuracy_by_type, key=latest_r.accuracy_by_type.get)
            #print(f"2: {weakest_cat}")
    
    # few-shot CoT
    few_shots = []
    
    # history parent strategy
    parent_strategy = None
    if history and history.strategies:
        parent_strategy = history.strategies[-1] # latest
        
    parent_few_shots = parent_strategy.few_shot_examples if parent_strategy else []
    
    # filter few-shot CoT from parent strategy and make sure it not the bad ones
    parent_good_examples = [
        ex for ex in parent_few_shots 
        if classify_question_type(ex.answer) != weakest_cat
    ]

    dataset_candidates = []
    if train_dataset:
        for row in train_dataset:
            gold_prog = row.get("answer", "")
            cat = classify_question_type(gold_prog)
            
            if cat == weakest_cat and _is_valid_dsl_program(gold_prog):
                dataset_candidates.append(row)
            
            # up to 2
            if len(dataset_candidates) >= 2:
                break

    # CoT
    new_few_shots = []
    for row in dataset_candidates:
        p = row.get("passage", row.get("context", ""))
        q = row.get("question", "")
        a = row.get("answer", "")
        reasoning = generate_few_shot_reasoning(p, q, a, weakest_cat, model)
        new_few_shots.append(FewShotExample(
            passage=p,
            question=q,
            answer=a,
            reasoning=reasoning
        ))

    # Ghép nhóm sửa sai mới với nhóm hoạt động tốt được giữ lại từ cha
    few_shots = [
        FewShotExample(
            passage=ex.passage,
            question=ex.question,
            answer=ex.answer,
            reasoning=ex.reasoning
        ) for ex in parent_good_examples
    ] + new_few_shots

    # Fallback when not returning anything
    if not few_shots and parsed_schema and parsed_schema.few_shot_examples:
        few_shots = [
            FewShotExample(
                passage=ex.passage,
                question=ex.question,
                answer=ex.answer,
                reasoning=ex.reasoning
            ) for ex in parsed_schema.few_shot_examples
        ]

    # CoT format
    cot_val = parsed_schema.cot_format.lower()
    if cot_val not in _VALID_COT:
        cot_val = "none"


    new_strategy = Strategy(
        id=str(uuid.uuid4()),
        prompt_template=parsed_schema.instruction_phrasing,
        cot_format=CoTFormat(cot_val),
        few_shot_examples=few_shots,
        retrieval_config=RetrievalConfig(top_k=5),
        metadata=StrategyMetadata(iteration=len(history.strategies) + 1)
    )

    return new_strategy, total_tokens
    
# -----------------------------------------------------------------------------------------

def propose_self(
    history: StrategyHistory,
    model,  # QwenInference
    max_retries: int = 5,
    parent_strategy_id: Optional[str] = None,
    train_dataset: Optional[Dataset] = None,
) -> tuple[Strategy, int]:
    """
    Use the Qwen inference model itself to propose a new strategy.

    TODO: Implement strategy proposal and dynamic few-shot selection.
    Steps:
      1. Build propose message.
      2. Call model to generate a free-form proposal.
      3. Clean thinking tags.
      4. Coerce into a JSON ProposerSchema dictionary.
      5. Identify weakest category from reflection.
      6. Select up to 2 matching training examples and generate CoT reasoning for them.
      7. Validate generated/extracted few-shot programs using _is_valid_dsl_program().
      8. Return a new Strategy object and meta token usage.
    """
    # --- YOUR CODE HERE ---
    
    # prompt message
    propose_message = _build_propose_message(
        history=history,
        parent_strategy_id=parent_strategy_id
    ) 
    propose_prompt = model.format_prompt(
        system_message=_SYSTEM_PROPOSE,
        user_message=propose_message,
        enable_thinking=True
    )
    
    # free-form proposal and clean thinking tags
    first_proposal = model.generate_text(propose_prompt)
    cleaned_first_proposal = re.sub(r"<think>.*?</think>", "", first_proposal, flags=re.DOTALL).strip()
    
    # second pass with json guided proposal 
    second_propose_prompt = model.format_prompt(
        system_message=_SYSTEM_PROPOSE,
        user_message=cleaned_first_proposal,
        enable_thinking=True
    )
    second_proposal = model.generate_text(
        second_propose_prompt,
        guided_json=ProposerSchema.model_json_schema()    
    )
    
    # parse to json 
    try:
        json_proposal = json.loads(second_proposal)
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        json_proposal = {}
        
    # identify the weakest category from the latest reflection
    weakest_category = "other"
    target_reflection = None
    target_strategy = None
    
    if parent_strategy_id is not None:
        # from parent_strategy to get target strategy
        for s, r in zip(history.strategies, history.reflections):
            if s.id == parent_strategy_id:
                target_reflection = r
                target_strategy = s
                break
    else:
        # get latest target_strategy
        target_reflection = history.latest_reflection()
        target_strategy = history.latest_strategy()
    if target_reflection and target_reflection.accuracy_by_type:
        # from target_strategy get the worst reflection
        weakest_category = min(
            target_reflection.accuracy_by_type, 
            key=target_reflection.accuracy_by_type.get
        ) # cat = {division, multiply, add, subtract}
        
    # 2 matching examples for weakest category
    few_shot_examples = []
    if train_dataset is not None and weakest_category != "other":
        candidates = [ex for ex in train_dataset if classify_question_type(ex["answer"]) == weakest_category] 
        
        # prioritize multi-step chains (#1, #2 references) for all arithmetic types (hardest)
        if weakest_category in {"addition", "subtraction", "multiplication", "division"}:
            candidates.sort(key=lambda ex: -ex["answer"].count(","))
            
        matching_examples = [
            FewShotExample(
                passage=ex["context"],
                question=ex["question"],
                answer=ex["answer"],
                reasoning=generate_few_shot_reasoning(
                    ex["context"], ex["question"], ex["answer"], 
                    weakest_category, model, 
                    max_attempts=max_retries
                )
            )
            for ex in candidates
        ]
    few_shot_examples = matching_examples[:2]
    
    # validate few-shot programs include parent examples
    valid_few_shot_examples = list(target_strategy.few_shot_examples) if target_strategy else []
    for example in few_shot_examples:
        # new examples
        if _is_valid_dsl_program(example.answer):
            valid_few_shot_examples.append(example)
        else:
            logger.warning(f"Invalid DSL program: {example.answer}")
    # prevent prompts growing (seed 3 examples + 2 new per iteration)
    valid_few_shot_examples = valid_few_shot_examples[:5]
    
    # return new strategy, token usage
    fallback_message = (
        target_strategy.prompt_template if target_strategy
        else "You are a professional Financial Analyst. Answer the questions following and using the DSL form to calculate the answer."
    )  
      
    _raw_phrasing = json_proposal.get("instruction_phrasing") or ""
    # reject English-only or very short templates
    _has_vietnamese = any('\u00c0' <= c <= '\u1ef9' for c in _raw_phrasing)
    prompt_template = _raw_phrasing if (_has_vietnamese and len(_raw_phrasing) > 30) else fallback_message
    
    new_strategy = Strategy(
        id=str(uuid.uuid4()),
        prompt_template=prompt_template,
        cot_format=CoTFormat(json_proposal.get("cot_format") if json_proposal.get("cot_format") in _VALID_COT else "none"),
        few_shot_examples=valid_few_shot_examples,
        retrieval_config=RetrievalConfig(
            enabled=True,
            top_k=max_retries
        ),
        metadata=StrategyMetadata(
            iteration=len(history.strategies),
            parent_id=parent_strategy_id,
        )
    )
    
    total_meta_tokens = model.count_tokens(first_proposal) + model.count_tokens(json_proposal) if bool(json_proposal) else 0
    
    return new_strategy, total_meta_tokens