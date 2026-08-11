"""
self_reflector.py — Self-optimization reflector: uses Qwen itself as the meta-agent.

Qwen analyses its own failure cases and generates a hypothesis for improvement.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

from src.executor import EvalResult
from src.strategy import Reflection, Strategy, CoTFormat
from pydantic import BaseModel, Field

class ReflectionSchema(BaseModel):
    accuracy_by_type: dict[str, float] = Field(..., description="Mapping from question category to accuracy (0.0 to 1.0)")
    failure_patterns: list[str] = Field(..., description="List of observed error patterns")
    hypothesis: str = Field(..., description="A concrete, testable hypothesis for why the strategy failed")
    summary: str = Field(..., description="One-paragraph prose summary of the reflection")

logger = logging.getLogger(__name__)

_SYSTEM_REFLECT = """\
Bạn là trợ lý nghiên cứu NLP đang phân tích hiệu suất của một chiến lược prompting \
trên bài toán giải toán tài chính tiếng Việt bằng cách lập chương trình (hàm toán học).

Dựa trên kết quả đánh giá và các lỗi sai, hãy:
1. Nhóm các lỗi sai thành các mẫu lỗi (failure patterns) thay vì chỉ nhìn vào loại phép toán. Các mẫu phổ biến:
   - Lỗi đơn vị/tỷ lệ (vd: kết quả cần tỷ lệ nhưng lại nhân 100 thành phần trăm)
   - Sai logic công thức (vd: câu hỏi hỏi tỷ trọng nhưng dùng phép trừ rồi chia, hoặc ngược lại)
   - Vi phạm cú pháp lồng hàm (vd: divide(table_average(...), x))
   - Trích xuất sai số (vd: lấy số lớn nhất/nổi bật nhất thay vì số đúng ngữ cảnh)
2. Phân tích nguyên nhân sâu xa vì sao prompt hiện tại gây ra các lỗi trên.
3. Đề xuất giả thuyết cải thiện có thể kiểm chứng được cho template prompt.

YÊU CẦU ĐỘ DÀI VÀ CẤU TRÚC (BẮT BUỘC):
- Viết ngắn gọn và súc tích. Tổng độ dài toàn bộ bài phân tích/suy nghĩ KHÔNG ĐƯỢC vượt quá 500 từ.
- KHÔNG lặp từ, không viết dông dài, không tự tạo ra văn bản rác hoặc ký tự lặp vô nghĩa.
- Giả thuyết: tối đa 2 câu.
- Tóm tắt (summary): tối đa 1 đoạn văn ngắn (3-4 câu)."""


def _build_reflect_message(strategy: Strategy, eval_result: EvalResult, progressive: bool = True) -> str:
    lines = [
        f"=== Chiến lược ===",
        f"CoT: {strategy.cot_format.value}",
        f"Template: {strategy.prompt_template[:300]!r}",
        f"\n=== Kết quả đánh giá ===",
        f"Độ chính xác tổng: {eval_result.accuracy:.3f} ({eval_result.num_correct}/{eval_result.num_examples})",
        "\nĐộ chính xác theo loại câu hỏi:",
    ]
    for q_type, acc in sorted(eval_result.accuracy_by_type.items(), key=lambda x: x[1]):
        count = eval_result.count_by_type.get(q_type, 0)
        lines.append(f"  {q_type}: {acc:.3f} ({count} ví dụ)")

    # Check for token budget collapse/truncation
    avg_out_tokens = 0
    if eval_result.per_question:
        avg_out_tokens = sum(r.output_tokens for r in eval_result.per_question) / len(eval_result.per_question)
    
    limit = 1024 if strategy.cot_format != CoTFormat.NONE else 256
    if avg_out_tokens >= 0.9 * limit:
        lines.append(
            "\n[CẢNH BÁO CỰC KỲ QUAN TRỌNG: SỰ CỐ GIỚI HẠN TOKEN / LẶP VÔ HẠN]\n"
            f"Số lượng token đầu ra trung bình mỗi câu hỏi ({avg_out_tokens:.1f}) đã đạt sát giới hạn tối đa ({limit}).\n"
            "Mô hình đã viết quá nhiều giải thích/suy nghĩ dông dài hoặc bị lặp vô hạn và BỊ CẮT GIỮA CHỪNG trước khi kịp trả về chương trình!\n"
            "Để khắc phục, bạn PHẢI tắt Chain-of-Thought (chuyển cot_format thành 'none') HOẶC giới hạn nghiêm ngặt độ dài suy nghĩ (tối đa 2 câu) "
            "và yêu cầu trả về trực tiếp định dạng PROGRAM:.\n"
        )

    # ----------------------------------------------------------------
    # Progressive Context Management
    # ----------------------------------------------------------------
    # TODO: Implement progressive decay for top_k failures based on iteration.
    # - If progressive is True:
    #   - For iteration <= 1: select top_k = 5 failures
    #   - For iteration == 2: select top_k = 3 failures
    #   - For iteration >= 3: select top_k = 1 failure
    # - Else:
    #   - select top_k = 5 failures
    # ----------------------------------------------------------------
    # --- YOUR CODE HERE ---
    #top_k = 5 # Placeholder
    
    if progressive:
        iteration = strategy.metadata.iteration
        if iteration <= 1:
            top_k = 5
        elif iteration == 2:
            top_k = 3
        else:
            top_k = 1
    else:
        top_k = 5    
        
# ----------------------------------------   
    iteration = strategy.metadata.iteration
    logger.info("Self-Reflector Progressive Context: iteration=%d, selected top_k=%d failures.", iteration, top_k)
    failures = eval_result.failures(top_k=top_k)
    lines.append("\n=== Các lỗi sai tiêu biểu ===")
    for i, f in enumerate(failures, 1):
        if progressive and iteration >= 3:
            passage_text = f.passage[:200] + "..." if len(f.passage) > 200 else f.passage
            output_text = f.raw_output[:100] + "..." if len(f.raw_output) > 100 else f.raw_output
            lines.append(
                f"\nLỗi {i}:\n"
                f"  Ngữ cảnh (Đoạn văn rút gọn): {passage_text}\n"
                f"  Câu hỏi: {f.question}\n"
                f"  Đúng: {f.gold_answer} (Giá trị: {f.gold_val}) | Dự đoán: {f.predicted_answer} (Giá trị: {f.predicted_val})\n"
                f"  Output: {output_text}"
            )
        else:
            lines.append(
                f"\nLỗi {i}:\n"
                f"  Ngữ cảnh (Đoạn văn/Bảng): {f.passage[:1000]}...\n"
                f"  Câu hỏi: {f.question}\n"
                f"  Đúng: {f.gold_answer} (Giá trị: {f.gold_val}) | Dự đoán: {f.predicted_answer} (Giá trị: {f.predicted_val})\n"
                f"  Output: {f.raw_output[:150]}"
            )

    return "\n".join(lines)


def reflect_self123(
    strategy: Strategy,
    eval_result: EvalResult,
    model,  # QwenInference
    max_retries: int = 5,
    progressive: bool = True,
) -> tuple[Reflection, int]:
    """
    Use the Qwen inference model itself to reflect on evaluation results.

    TODO: Implement the reflection loop with Pydantic schema validation.
    Steps:
      1. Build reflect message.
      2. Call model.generate_text to perform a first-pass free-form analysis.
      3. Clean thinking tags from the output.
      4. Perform a second-pass coercion request using model.generate_text(..., guided_json=ReflectionSchema.model_json_schema()).
      5. Validate and parse the returned JSON into the Reflection class.
      6. Return Reflection object and estimated token usage.
    """
    # --- YOUR CODE HERE ---
    # Delete the raise statement below and replace it with your implementation.
    # raise NotImplementedError("reflect_self() is not implemented yet.")
    
    
    # Ver 1 -------------------------------------------------------------------------------------------------------
    # total_tokens = 0
    
    # # first pass
    # # self-reflect
    # user_mess = _build_reflect_message(
    #     strategy, 
    #     eval_result, 
    #     progressive=progressive
    # )
    
    # # model generate text 1
    # prompt_first = model.format_prompt(
    #     system_message=_SYSTEM_REmodal run run_modal.py::smokeFLECT,
    #     user_message=user_mess,
    #     enable_thinking=True
    # )
    
    # out_first = model.generate_text(
    #     prompt=prompt_first, 
    # )

    # # clean thinking tags 1
    
    # # Different potential return types
    # if isinstance(out_first, str):
    #     text_first = out_first
    #     inp_toks = max(1, len(str(prompt_first)) // 4)
    #     out_toks = max(1, len(text_first) // 4)
    # elif isinstance(out_first, dict):
    #     text_first = out_first.get("raw_output", "")
    #     inp_toks = out_first.get("input_tokens", 0)
    #     out_toks = out_first.get("output_tokens", 0)
    # else: 
    #     # Object type fallback
    #     text_first = getattr(out_first, "raw_output", str(out_first))
    #     inp_toks = getattr(out_first, "input_tokens", 0)
    #     out_toks = getattr(out_first, "output_tokens", 0)
        
    # total_tokens += (inp_toks + out_toks)
     
    # cleaned_text_first = re.sub(
    #     r"<think>.*?</think>", "", 
    #     text_first, flags=re.DOTALL).strip()
    
    # # second pass
    # schema = ReflectionSchema.model_json_schema()
    # second_message = f"{user_mess}\n\nModel's initial analysis:\n{cleaned_text_first}\n\nPlease format the above analysis strictly into the requested JSON schema."
    # prompt_second = model.format_prompt(
    #     system_message=_SYSTEM_REFLECT,
    #     user_message=second_message,
    #     #user_message=cleaned_text_first,
    #     enable_thinking=True
    # )
    # for attempt in range(max_retries):   
    # #try:
    #     try:
    #         out_second = model.generate_text(
    #             prompt=prompt_second,
    #             guided_json=schema   
    #         )
    #         # Different potential return types
    #         if isinstance(out_second, str):
    #             text_second = out_second
    #             inp_toks = max(1, len(str(prompt_second)) // 4)
    #             out_toks = max(1, len(text_second) // 4)
    #         elif isinstance(out_second, dict):
    #             text_second = out_second.get("raw_output", "")
    #             inp_toks = out_second.get("input_tokens", 0)
    #             out_toks = out_second.get("output_tokens", 0)
    #         else: 
    #             # Object type fallback
    #             text_second = getattr(out_second, "raw_output", str(out_second))
    #             inp_toks = getattr(out_second, "input_tokens", 0)
    #             out_toks = getattr(out_second, "output_tokens", 0)
                
    #         total_tokens += (inp_toks + out_toks)

    #         # validate and parse json
    #         json_str = text_second
    #         if "```json" in json_str:
    #             json_str = json_str.split("```json")[1].split("```")[0]
    #         elif "```" in json_str:
    #             json_str = json_str.split("```")[1].split("```")[0]   
                        
    #         parsed_json = json.loads(json_str.strip())
            
    #         validated_schema = ReflectionSchema(**parsed_json)
            
    #         # Reflection model
    #         reflection = Reflection(
    #             strategy_id=strategy.id,
    #             accuracy_by_type=validated_schema.accuracy_by_type,
    #             top_failures=validated_schema.failure_patterns,
    #             hypothesis=validated_schema.hypothesis,
    #             summary=validated_schema.summary,
    #             raw_response=text_second
    #         )
            
    #         return reflection, total_tokens
        
    #     except Exception as e:
    #         logger.warning("Failed to parse JSON reflection (attempt %d/%d): %s", attempt + 1, max_retries, e)
    
    # #except:
    # # Fallback response in case all retries fail
    # logger.error("Failed to generate valid JSON reflection after %d retries.", max_retries)
    # fallback_reflection = Reflection(
    #     strategy_id=strategy.id,
    #     accuracy_by_type={},
    #     top_failures=[{"pattern": "Lỗi: Không thể phân tích JSON từ đầu ra của mô hình."}],
    #     hypothesis="Chiến lược hiện tại yếu nhất do mô hình không thể tự đánh giá",
    #     summary="Fallback: Parsing JSON failed.",
    #     raw_response="[Fallback] Process failed."
    # )
    # return fallback_reflection, 0
    
    # -----------------------------------------------------------------------------------------------------
    
    
    # Ver 2 ----------------------------------------------------------------------------------------------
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
      
    try:
        total_tokens = 0
        # self-reflect
        user_mess = _build_reflect_message(
            strategy, 
            eval_result, 
            progressive=progressive
        )
        
        # first pass
        prompt_first = model.format_prompt(
            system_message=_SYSTEM_REFLECT,
            user_message=user_mess,
            enable_thinking=True
        )
        out_first = model.generate_text(
            prompt=prompt_first, 
        )
        text_first, total_tokens = model_result_norm(out_first, prompt_first, total_tokens)

        # clean thinking tags
        cleaned_text_first = re.sub(
            r"<think>.*?</think>", "", 
            text_first, flags=re.DOTALL).strip()
        
        # second pass
        schema = ReflectionSchema.model_json_schema()
        second_message = f"{user_mess}\n\nModel's initial analysis:\n{cleaned_text_first}\n\nPlease format the above analysis strictly into the requested JSON schema."
        prompt_second = model.format_prompt(
            system_message=_SYSTEM_REFLECT,
            user_message=second_message,
            #user_message=cleaned_text_first,
            enable_thinking=True
        )
        for attempt in range(max_retries):   
            try:
                out_second = model.generate_text(
                    prompt=prompt_second,
                    guided_json=schema   
                )
                text_second, total_tokens = model_result_norm(out_second, prompt_second, total_tokens)

                # validate and parse json
                json_str = text_second
                if "```json" in json_str:
                    json_str = json_str.split("```json")[1].split("```")[0]
                elif "```" in json_str:
                    json_str = json_str.split("```")[1].split("```")[0]   
                            
                parsed_json = json.loads(json_str.strip())
                
                validated_schema = ReflectionSchema(**parsed_json)
                
                # Reflection model
                reflection = Reflection(
                    strategy_id=strategy.id,
                    accuracy_by_type=validated_schema.accuracy_by_type,
                    top_failures=validated_schema.failure_patterns,
                    hypothesis=validated_schema.hypothesis,
                    summary=validated_schema.summary,
                    raw_response=text_second
                )
                
                return reflection, total_tokens
            
            except Exception as e:
                logger.warning("Failed to parse JSON reflection (attempt %d/%d): %s", attempt + 1, max_retries, e)
    
    except Exception as e:
        logger.error("Self-Reflection process failed: %s", e)
        
    # Fallback response in case all retries fail
    logger.error("Failed to generate valid JSON reflection after %d retries.", max_retries)
    fallback_reflection = Reflection(
        strategy_id=strategy.id,
        accuracy_by_type={},
        top_failures=[{"pattern": "Lỗi: Không thể phân tích JSON từ đầu ra của mô hình."}],
        hypothesis="Chiến lược hiện tại yếu nhất do mô hình không thể tự đánh giá",
        summary="Fallback: Parsing JSON failed.",
        raw_response="[Fallback] Process failed."
    )
    return fallback_reflection, 0
    
    # ----------------------------------------------------------------------------------------------------
    

def reflect_self(
    strategy: Strategy,
    eval_result: EvalResult,
    model,  # QwenInference
    max_retries: int = 5,
    progressive: bool = True,
) -> tuple[Reflection, int]:
    """
    Use the Qwen inference model itself to reflect on evaluation results.

    TODO: Implement the reflection loop with Pydantic schema validation.
    Steps:
      1. Build reflect message.
      2. Call model.generate_text to perform a first-pass free-form analysis.
      3. Clean thinking tags from the output.
      4. Perform a second-pass coercion request using model.generate_text(..., guided_json=ReflectionSchema.model_json_schema()).
      5. Validate and parse the returned JSON into the Reflection class.
      6. Return Reflection object and estimated token usage.
    """
    # --- YOUR CODE HERE ---

    # reflect message
    reflect_message = _build_reflect_message(
        strategy=strategy,
        eval_result=eval_result,
        progressive=progressive
    )
    reflect_prompt = model.format_prompt(
        system_message=_SYSTEM_REFLECT, 
        user_message=reflect_message, 
        enable_thinking=True
    )
    
    # first-pass free form and clean think tag
    first_pass = model.generate_text(reflect_prompt)
    cleaned_first_pass = re.sub(r"<think>.*?</think>", "", first_pass, flags=re.DOTALL).strip()
    
    # second-pass with json guided reflection template
    second_reflect_prompt = model.format_prompt(
        system_message=_SYSTEM_REFLECT, 
        user_message=cleaned_first_pass, 
        enable_thinking=True
    )
    second_pass = model.generate_text(
        second_reflect_prompt,
        guided_json=ReflectionSchema.model_json_schema(),
        top_k = max_retries   
    )
    
    # parse json
    try:
        json_reflection = json.loads(second_pass)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        json_reflection = {}
        
    # return reflection output, count token usage
    top_failures = [{i: f for i, f in enumerate(json_reflection.get("top_failures", []))}]
    
    reflection_output = Reflection(
        strategy_id=strategy.id,
        accuracy_by_type=eval_result.accuracy_by_type,
        top_failures=top_failures,
        hypothesis=json_reflection.get("hypothesis", "Chiến lược hiện tại yếu nhất"),
        summary=json_reflection.get("summary", "Fallback: Không thể phân tích phản ánh. Cần điều chỉnh chiến lược prompting để cải thiện độ chính xác."),
        raw_response=second_pass,
    )
    
    total_meta_tokens = model.count_tokens(first_pass) + model.count_tokens(second_pass) if bool(json_reflection) else 0
    
    return reflection_output, total_meta_tokens