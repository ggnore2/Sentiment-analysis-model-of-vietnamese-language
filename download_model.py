import os

os.environ["TRANSFORMERS_NO_TF_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_FLAX_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_name = "wonrax/phobert-base-vietnamese-sentiment"
save_path = "./models/phobert-sentiment"

model = AutoModelForSequenceClassification.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print("Model saved to", save_path)
