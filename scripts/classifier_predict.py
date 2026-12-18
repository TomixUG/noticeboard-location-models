import json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class LocationClassifier:
    def __init__(self, model_dir: str):
        # 1. Load the model and tokenizer from the saved directory
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)

        # 2. Load the label mapping to translate output IDs back to strings (e.g. 0 -> "PUBLIC_AUTHORITY")
        with open(f"{model_dir}/label_mapping.json", "r", encoding="utf-8") as f:
            mapping = json.load(f)
            self.id2label = mapping["id2label"]

        # 3. Move to GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def predict(
        self, candidate: str, context: str, notice_name: str | None = None
    ) -> dict:
        # Prepend the notice name if your model was trained with --use-notice-name
        if notice_name:
            context = f"[NOTICE: {notice_name}] {context}"

        # Tokenize the input exactly like we did during training
        inputs = self.tokenizer(
            context, candidate, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)

        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Get the predicted class ID and its probability
        logits = outputs.logits[0]
        probs = torch.softmax(logits, dim=0)
        predicted_id = torch.argmax(probs).item()

        return {
            "predicted_label": self.id2label[str(predicted_id)],
            "confidence": probs[predicted_id].item(),
            "all_scores": {
                self.id2label[str(i)]: probs[i].item() for i in range(len(probs))
            },
        }


if __name__ == "__main__":
    # Example usage:
    model_dir = "models/robeczech-location-classifier"

    try:
        classifier = LocationClassifier(model_dir)

        # Fake example matching your data
        # candidate = "Masarykovo nám. 44/4, 789 01 Zábřeh"
        # context = "Soudní exekutor Mgr. Marcel Kubis, se sídlem Masarykovo nám. 44/4, 789 01 Zábřeh pověřený provedením exekuce..."

        candidate = "Králově Poli 12, 60001 Brno"
        context = "Vedení města Brna, sídlící v Králově Poli 12, 60001 Brno se rozhodlo, že firmě Tomix Software s.r.o se sídlem v Brožíkova 11 Nový Jičín 74101 dá zakázku udělat nový informační systém pro Brno."
        notice_name = "DV 139EX 26081/14-380"

        result = classifier.predict(candidate, context, notice_name)

        print(f"\nCandidate: {candidate}")
        print(
            f"Prediction: {result['predicted_label']} ({result['confidence']:.1%} confidence)\n"
        )

        print("All scores:")
        sorted_scores = sorted(
            result["all_scores"].items(), key=lambda x: x[1], reverse=True
        )
        for label, score in sorted_scores:
            print(f"  {label:30s} {score:6.2%}")

    except Exception as e:
        print(f"Failed to load model from {model_dir}: {e}")
        print("Make sure you have trained the model first!")
