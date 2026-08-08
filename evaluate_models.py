from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import re
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None

try:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover - optional for rejudge-only runs
    torch = None
    PeftModel = None
    AutoModelForCausalLM = None
    AutoTokenizer = None


@dataclasses.dataclass(frozen=True)
class Sample:
    sample_id: int
    system_prompt: str
    user_prompt: str
    reference_answer: str
    category: str


@dataclasses.dataclass
class SampleResult:
    sample_id: int
    category: str
    question: str
    reference_answer: str
    base_answer: str
    lora_answer: str
    judge_winner: str
    judge_reason: str
    base_score: int
    lora_score: int
    exact_match_base: bool
    exact_match_lora: bool


CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("basvuru", ("başvuru", "basvuru", "sbs", "form", "evrak")),
    ("tarih_sure", ("ne zaman", "hangi dönem", "kaç gün", "süre", "tarih", "başlangıç", "bitiş")),
    ("obs", ("obs", "staj dersi", "ders seç", "dersini", "transkript")),
    ("belge_yukleme", ("imza", "kaşe", "mühür", "yükle", "yüklemek", "belge", "fotoğraf", "fakülte no")),
    ("rapor_defter", ("rapor", "defter", "değerlendir", "mülakat", "proje", "kaynak kod")),
    ("firma", ("firma", "şirket", "kurum", "departman", "mühendis")),
]

JUDGE_CONCEPT_CONTEXT = (
    "Bu proje, Düzce Üniversitesi Bilgisayar Mühendisliği öğrencilerinin staj sürecine yönelik Türkçe bir FAQ asistanıdır. "
    "Sorular; staj başvurusu, SBS, OBS, belge yükleme, rapor/defter ve firma uygunluğu gibi resmi süreçlere ilişkindir. "
    "Doğru cevaplar genellikle kısa, prosedürel ve kurumun belirlediği kurallara sadık olur. "
    "Genel öneriler, belirsiz yönlendirmeler veya referansta olmayan ek varsayımlar puanı düşürmelidir. "
    "Hakem, modelin ne kadar yardımcı olduğundan çok referans cevaba ne kadar sadık ve doğru olduğuna odaklanmalıdır."
)


def load_env_file(env_path: Path) -> None:
    if load_dotenv is not None and env_path.exists():
        load_dotenv(env_path)
        return

    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[\u200b\ufeff]", "", text)
    text = re.sub(r"[\s\u00a0]+", " ", text)
    text = re.sub(r"[^\w\sçğıöşüÇĞİÖŞÜ.-]", "", text)
    return text.strip(" .-\t\n\r")


def exact_match(prediction: str, reference: str) -> bool:
    return normalize_text(prediction) == normalize_text(reference)


def detect_category(question: str, reference: str) -> str:
    haystack = f"{question} {reference}".lower()
    for category, keywords in CATEGORY_RULES:
        if any(keyword in haystack for keyword in keywords):
            return category
    return "diger"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                samples.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} in {path}") from exc
    return samples


def extract_samples(path: Path, limit: int | None = None) -> list[Sample]:
    raw_samples = read_jsonl(path)
    samples: list[Sample] = []

    for index, raw_sample in enumerate(raw_samples, start=1):
        messages = raw_sample.get("messages") or []
        system_prompt = ""
        user_prompt = ""
        reference_answer = ""

        for message in messages:
            role = message.get("role")
            content = message.get("content", "")
            if role == "system" and not system_prompt:
                system_prompt = content
            elif role == "user" and not user_prompt:
                user_prompt = content
            elif role == "assistant" and not reference_answer:
                reference_answer = content

        if not user_prompt or not reference_answer:
            raise ValueError(f"Sample {index} in {path} is missing user or assistant content.")

        category = detect_category(user_prompt, reference_answer)
        samples.append(
            Sample(
                sample_id=index,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                reference_answer=reference_answer,
                category=category,
            )
        )

    if limit is not None:
        samples = samples[:limit]

    return samples


def torch_dtype_for_device() -> torch.dtype:
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def build_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass

    prompt_parts = []
    if system_prompt:
        prompt_parts.append(f"System: {system_prompt}")
    prompt_parts.append(f"User: {user_prompt}")
    prompt_parts.append("Assistant:")
    return "\n".join(prompt_parts)


def generate_answer(
    model: Any,
    tokenizer: Any,
    sample: Sample,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    prompt = build_prompt(tokenizer, sample.system_prompt, sample.user_prompt)
    inputs = tokenizer(prompt, return_tensors="pt")

    device = next(model.parameters()).device
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if temperature > 0:
        generation_kwargs["do_sample"] = True
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p
    else:
        generation_kwargs["do_sample"] = False

    with torch.no_grad():
        output_tokens = model.generate(**inputs, **generation_kwargs)

    input_length = inputs["input_ids"].shape[-1]
    generated_tokens = output_tokens[0][input_length:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    return answer


def openai_chat_completion(model: str, messages: list[dict[str, str]], api_key: str) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API request failed: {exc.code} {exc.reason}\n{error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenAI API request failed: {exc}") from exc

    data = json.loads(body)
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def judge_pair(
    *,
    api_key: str,
    judge_model: str,
    sample: Sample,
    answer_a: str,
    answer_b: str,
    reference_answer: str,
    concept_context: str = JUDGE_CONCEPT_CONTEXT,
) -> tuple[str, int, int, str]:
    judge_messages = [
        {
            "role": "system",
            "content": (
                "Sen tarafsız bir değerlendirme hakemisin. Türkçe kısa FAQ cevaplarını referans cevaba göre değerlendir. "
                f"Bağlam: {concept_context} "
                "Yalnızca geçerli JSON döndür. JSON alanları: winner (A, B, tie), scores (A ve B için 0-100 tam sayı), "
                "reason (kısa Türkçe gerekçe). Doğruluk, eksiksizlik ve halüsinasyon olmamasına öncelik ver."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Soru: {sample.user_prompt}\n\n"
                f"Referans cevap: {reference_answer}\n\n"
                f"A cevabı: {answer_a}\n\n"
                f"B cevabı: {answer_b}\n\n"
                "Kurallar:\n"
                "- Referansa daha sadık ve daha doğru olan cevabı seç.\n"
                "- İkisi de benzer derecede iyiyse tie ver.\n"
                "- Sadece JSON döndür."
            ),
        },
    ]

    response = openai_chat_completion(judge_model, judge_messages, api_key)
    winner = str(response.get("winner", "tie")).strip().lower()
    scores = response.get("scores") or {}
    reason = str(response.get("reason", "")).strip()

    def coerce_score(value: Any) -> int:
        try:
            return int(round(float(value)))
        except (TypeError, ValueError):
            return 0

    score_a = coerce_score(scores.get("A"))
    score_b = coerce_score(scores.get("B"))
    score_a = max(0, min(100, score_a))
    score_b = max(0, min(100, score_b))

    if winner not in {"a", "b", "tie"}:
        if score_a > score_b:
            winner = "a"
        elif score_b > score_a:
            winner = "b"
        else:
            winner = "tie"

    return winner, score_a, score_b, reason


def load_rejudge_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("results")
    if not isinstance(records, list):
        raise ValueError(f"Invalid results file: {path}")
    return records


def remap_judge_winner(winner: str, a_is_base: bool) -> str:
    winner = winner.lower()
    if winner == "tie":
        return "tie"
    if a_is_base:
        return "base" if winner == "a" else "lora"
    return "lora" if winner == "a" else "base"


def summarize_results(results: list[SampleResult]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {"total": 0}

    base_wins = sum(1 for result in results if result.judge_winner == "base")
    lora_wins = sum(1 for result in results if result.judge_winner == "lora")
    ties = sum(1 for result in results if result.judge_winner == "tie")

    base_exact = sum(1 for result in results if result.exact_match_base)
    lora_exact = sum(1 for result in results if result.exact_match_lora)

    base_scores = [result.base_score for result in results]
    lora_scores = [result.lora_score for result in results]

    categories: dict[str, list[SampleResult]] = defaultdict(list)
    for result in results:
        categories[result.category].append(result)

    category_summary: dict[str, dict[str, Any]] = {}
    for category, items in sorted(categories.items(), key=lambda item: item[0]):
        category_total = len(items)
        category_summary[category] = {
            "total": category_total,
            "base_win_pct": round(100 * sum(1 for item in items if item.judge_winner == "base") / category_total, 2),
            "lora_win_pct": round(100 * sum(1 for item in items if item.judge_winner == "lora") / category_total, 2),
            "tie_pct": round(100 * sum(1 for item in items if item.judge_winner == "tie") / category_total, 2),
            "base_exact_match_pct": round(100 * sum(1 for item in items if item.exact_match_base) / category_total, 2),
            "lora_exact_match_pct": round(100 * sum(1 for item in items if item.exact_match_lora) / category_total, 2),
            "base_avg_score_pct": round(sum(item.base_score for item in items) / category_total, 2),
            "lora_avg_score_pct": round(sum(item.lora_score for item in items) / category_total, 2),
        }

    return {
        "total": total,
        "base_win_pct": round(100 * base_wins / total, 2),
        "lora_win_pct": round(100 * lora_wins / total, 2),
        "tie_pct": round(100 * ties / total, 2),
        "base_exact_match_pct": round(100 * base_exact / total, 2),
        "lora_exact_match_pct": round(100 * lora_exact / total, 2),
        "base_avg_score_pct": round(sum(base_scores) / total, 2),
        "lora_avg_score_pct": round(sum(lora_scores) / total, 2),
        "category_summary": category_summary,
    }


def format_summary_markdown(summary: dict[str, Any]) -> str:
    lines = ["# Evaluation Summary", ""]
    if summary.get("total", 0) == 0:
        lines.append("No samples were evaluated.")
        return "\n".join(lines)

    lines.extend(
        [
            f"- Total samples: {summary['total']}",
            f"- Base win %: {summary['base_win_pct']}",
            f"- LoRA win %: {summary['lora_win_pct']}",
            f"- Tie %: {summary['tie_pct']}",
            f"- Base exact match %: {summary['base_exact_match_pct']}",
            f"- LoRA exact match %: {summary['lora_exact_match_pct']}",
            f"- Base judge score avg %: {summary['base_avg_score_pct']}",
            f"- LoRA judge score avg %: {summary['lora_avg_score_pct']}",
            "",
            "## Category Breakdown",
            "",
            "| Category | N | Base Win % | LoRA Win % | Tie % | Base Exact % | LoRA Exact % | Base Score % | LoRA Score % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for category, data in summary["category_summary"].items():
        lines.append(
            f"| {category} | {data['total']} | {data['base_win_pct']} | {data['lora_win_pct']} | {data['tie_pct']} | "
            f"{data['base_exact_match_pct']} | {data['lora_exact_match_pct']} | {data['base_avg_score_pct']} | {data['lora_avg_score_pct']} |"
        )

    return "\n".join(lines)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare gemma4-e2b-it base vs LoRA adapter on test.jsonl.")
    parser.add_argument("--test-file", type=Path, default=Path("test.jsonl"), help="Path to test.jsonl")
    parser.add_argument(
        "--input-results-file",
        type=Path,
        default=None,
        help="Existing results.json file to rejudge instead of regenerating model answers",
    )
    parser.add_argument("--base-model-id", type=str, default="gemma4-e2b-it", help="Base model repo id or path")
    parser.add_argument("--adapter-repo-id", type=str, required=False, help="LoRA adapter repo id on Hugging Face")
    parser.add_argument("--output-dir", type=Path, default=Path("eval_results"), help="Directory for outputs")
    parser.add_argument("--output-file", type=Path, default=None, help="Explicit output JSON file path")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples for a quick run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for judge answer ordering")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Max new tokens per generation")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Generation nucleus sampling top_p")
    parser.add_argument("--judge-model", type=str, default="gpt-4o-mini", help="OpenAI judge model")
    parser.add_argument("--skip-judge", action="store_true", help="Skip OpenAI judging and only run local generations")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    load_env_file(repo_root / ".env")

    rejudge_only = args.input_results_file is not None

    if rejudge_only:
        hf_token = ""
    else:
        if torch is None or PeftModel is None or AutoModelForCausalLM is None or AutoTokenizer is None:
            raise RuntimeError(
                "Required ML packages are missing. Install torch, transformers, and peft in the active environment."
            )
        hf_token = os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not hf_token:
            raise RuntimeError("HUGGINGFACE_API_KEY is missing. Put it in .env or export it before running the script.")

    if not args.skip_judge and not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Set it to use gpt-4o-mini as judge.")

    random.seed(args.seed)
    judge_api_key = os.getenv("OPENAI_API_KEY", "")

    if rejudge_only:
        input_results_file = args.input_results_file
        if input_results_file is None or not input_results_file.exists():
            raise FileNotFoundError(f"Input results file not found: {input_results_file}")

        source_records = load_rejudge_records(input_results_file)
        if args.limit is not None:
            source_records = source_records[: args.limit]

        results: list[SampleResult] = []
        for record in source_records:
            sample = Sample(
                sample_id=int(record["sample_id"]),
                system_prompt="",
                user_prompt=str(record["question"]),
                reference_answer=str(record["reference_answer"]),
                category=str(record["category"]),
            )
            base_answer = str(record["base_answer"])
            lora_answer = str(record["lora_answer"])

            base_is_a = random.choice([True, False])
            answer_a = base_answer if base_is_a else lora_answer
            answer_b = lora_answer if base_is_a else base_answer

            if args.skip_judge:
                judge_winner = "tie"
                base_score = 0
                lora_score = 0
                judge_reason = "Judge step skipped."
            else:
                winner, score_a, score_b, judge_reason = judge_pair(
                    api_key=judge_api_key,
                    judge_model=args.judge_model,
                    sample=sample,
                    answer_a=answer_a,
                    answer_b=answer_b,
                    reference_answer=sample.reference_answer,
                )
                judge_winner = remap_judge_winner(winner, a_is_base=base_is_a)
                if base_is_a:
                    base_score, lora_score = score_a, score_b
                else:
                    base_score, lora_score = score_b, score_a

            results.append(
                SampleResult(
                    sample_id=sample.sample_id,
                    category=sample.category,
                    question=sample.user_prompt,
                    reference_answer=sample.reference_answer,
                    base_answer=base_answer,
                    lora_answer=lora_answer,
                    judge_winner=judge_winner,
                    judge_reason=judge_reason,
                    base_score=base_score,
                    lora_score=lora_score,
                    exact_match_base=exact_match(base_answer, sample.reference_answer),
                    exact_match_lora=exact_match(lora_answer, sample.reference_answer),
                )
            )
    else:
        if not args.test_file.exists():
            raise FileNotFoundError(f"Test file not found: {args.test_file}")

        samples = extract_samples(args.test_file, limit=args.limit)
        if not samples:
            raise RuntimeError("No samples found in the test file.")

        dtype = torch_dtype_for_device()
        tokenizer = AutoTokenizer.from_pretrained(args.base_model_id, token=hf_token)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model_id,
            token=hf_token,
            torch_dtype=dtype,
            device_map="auto",
        )
        base_model.eval()

        adapter_repo_id = args.adapter_repo_id
        if not adapter_repo_id:
            raise RuntimeError("--adapter-repo-id is required so the LoRA adapter can be loaded from Hugging Face.")

        base_answers: dict[int, str] = {}
        for sample in samples:
            base_answers[sample.sample_id] = generate_answer(
                model=base_model,
                tokenizer=tokenizer,
                sample=sample,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )

        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        lora_base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model_id,
            token=hf_token,
            torch_dtype=dtype,
            device_map="auto",
        )
        lora_base_model.eval()
        lora_model = PeftModel.from_pretrained(lora_base_model, adapter_repo_id, token=hf_token)
        lora_model.eval()

        lora_answers: dict[int, str] = {}
        for sample in samples:
            lora_answers[sample.sample_id] = generate_answer(
                model=lora_model,
                tokenizer=tokenizer,
                sample=sample,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )

        del lora_model
        del lora_base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        results = []

        for sample in samples:
            base_answer = base_answers[sample.sample_id]
            lora_answer = lora_answers[sample.sample_id]

            base_is_a = random.choice([True, False])
            answer_a = base_answer if base_is_a else lora_answer
            answer_b = lora_answer if base_is_a else base_answer

            if args.skip_judge:
                judge_winner = "tie"
                base_score = 0
                lora_score = 0
                judge_reason = "Judge step skipped."
            else:
                winner, score_a, score_b, judge_reason = judge_pair(
                    api_key=judge_api_key,
                    judge_model=args.judge_model,
                    sample=sample,
                    answer_a=answer_a,
                    answer_b=answer_b,
                    reference_answer=sample.reference_answer,
                )
                judge_winner = remap_judge_winner(winner, a_is_base=base_is_a)
                if base_is_a:
                    base_score, lora_score = score_a, score_b
                else:
                    base_score, lora_score = score_b, score_a

            result = SampleResult(
                sample_id=sample.sample_id,
                category=sample.category,
                question=sample.user_prompt,
                reference_answer=sample.reference_answer,
                base_answer=base_answer,
                lora_answer=lora_answer,
                judge_winner=judge_winner,
                judge_reason=judge_reason,
                base_score=base_score,
                lora_score=lora_score,
                exact_match_base=exact_match(base_answer, sample.reference_answer),
                exact_match_lora=exact_match(lora_answer, sample.reference_answer),
            )
            results.append(result)

    summary = summarize_results(results)
    output_file = args.output_file
    if output_file is None:
        output_file = (args.output_dir / "results_2.json") if rejudge_only else (args.output_dir / "results.json")

    save_json(output_file, {
        "summary": summary,
        "results": [dataclasses.asdict(result) for result in results],
    })
    save_text(output_file.with_suffix(".md"), format_summary_markdown(summary))

    print(format_summary_markdown(summary))
    print(f"\nDetailed results saved to: {output_file}")
    print(f"Summary saved to: {output_file.with_suffix('.md')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())