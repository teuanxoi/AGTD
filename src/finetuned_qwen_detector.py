
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

BASE_DIR = Path(__file__).resolve().parent.parent
ADAPTER_DIR = (
    BASE_DIR / "models" / "qwen25_3b_qlora" / "best_adapter"
)

ID2LABEL = {
    0: "Human",
    1: "AI",
}


class FineTunedQwenDetector:
    def __init__(self):
        if not ADAPTER_DIR.exists():
            raise FileNotFoundError(
                f"Không tìm thấy adapter: {ADAPTER_DIR}"
            )

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL,
            use_fast=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Loading base model on CPU...")

        base_model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL,
            num_labels=2,
            id2label=ID2LABEL,
            label2id={"Human": 0, "AI": 1},
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )

        base_model.config.pad_token_id = self.tokenizer.pad_token_id

        print("Loading fine-tuned LoRA adapter...")

        self.model = PeftModel.from_pretrained(
            base_model,
            str(ADAPTER_DIR),
            is_trainable=False,
        )

        self.model.eval()
        self.device = torch.device("cpu")

        print("Fine-tuned Qwen loaded successfully!")

    def predict(self, text: str):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Văn bản đầu vào không được để trống.")

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]

        pred_id = int(torch.argmax(probs).item())

        return {
            "label": ID2LABEL[pred_id],
            "prob_human": float(probs[0]),
            "prob_ai": float(probs[1]),
        }


if __name__ == "__main__":
    detector = FineTunedQwenDetector()

    text = """
    Artificial intelligence is changing the way people
    work, learn, and communicate.
    """

    print(detector.predict(text))
