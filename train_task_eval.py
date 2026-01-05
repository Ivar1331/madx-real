import os
import numpy as np
from conllu import parse_incr
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoConfig, TrainingArguments, EvalPrediction
from adapters import AutoAdapterModel, AdapterConfig, AdapterTrainer
from adapters.composition import Stack
from seqeval.metrics import f1_score

# ===============================
# 1️⃣ SETUP & PATHS [CHANGED]
# ===============================
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
MODEL_NAME = "bert-base-multilingual-cased"

# Use the paths from your local training in Step 4
LOCAL_EN_ADAPTER = "./output/adapter_en/mlm"
LOCAL_HI_ADAPTER = "./output/adapter_hi/mlm"
LOCAL_FR_ADAPTER = "./output/adapter_fr/mlm"

# Use the .conllu files we downloaded in Step 1
DATA_PATHS = {
    "train_en": "data/en_ewt-ud-train.conllu",
    "val_en": "data/en_ewt-ud-dev.conllu",
    "test_hi": "data/hi_hdtb-ud-test.conllu",
    "test_fr": "data/fr_gsd-ud-test.conllu"
}

# ===============================
# 2️⃣ LOAD DATA (CoNLL-U)
# ===============================
def load_conllu(path):
    tokens, pos_tags = [], []
    with open(path, "r", encoding="utf-8") as f:
        for sent in parse_incr(f):
            t, p = [], []
            for tok in sent:
                if isinstance(tok["id"], int):
                    t.append(tok["form"])
                    p.append(tok["upos"])
            tokens.append(t)
            pos_tags.append(p)
    return Dataset.from_dict({"tokens": tokens, "pos_tags": pos_tags})

# [CHANGED] Updated to include French and your specific downloaded files
dataset = DatasetDict({
    "train": load_conllu(DATA_PATHS["train_en"]),
    "validation": load_conllu(DATA_PATHS["val_en"]),
    "test_hi": load_conllu(DATA_PATHS["test_hi"]),
    "test_fr": load_conllu(DATA_PATHS["test_fr"]),
})

# ===============================
# 3️⃣ TOKENIZATION
# ===============================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

# Standard Universal POS tags
label_list = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]
label2id = {l: i for i, l in enumerate(label_list)}
id2label = {i: l for l, i in label2id.items()}

def tokenize_and_align(examples):
    tokenized = tokenizer(examples["tokens"], is_split_into_words=True, truncation=True, padding="max_length", max_length=128)
    labels_out = []
    for i, tags in enumerate(examples["pos_tags"]):
        word_ids = tokenized.word_ids(i)
        label_ids = []
        prev = None
        for w in word_ids:
            if w is None: label_ids.append(-100)
            elif w != prev: label_ids.append(label2id.get(tags[w], label2id["X"]))
            else: label_ids.append(-100)
            prev = w
        labels_out.append(label_ids)
    tokenized["labels"] = labels_out
    return tokenized

dataset = dataset.map(tokenize_and_align, batched=True)
dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# ===============================
# 4️⃣ MODEL INITIALIZATION
# ===============================
config = AutoConfig.from_pretrained(MODEL_NAME, num_labels=len(label_list), id2label=id2label, label2id=label2id)
model = AutoAdapterModel.from_pretrained(MODEL_NAME, config=config)

# ===============================
# 5️⃣ LOAD LOCAL ADAPTERS [CHANGED]
# ===============================
# We load your locally trained language adapters instead of downloading from Hub
model.load_adapter(LOCAL_EN_ADAPTER, load_as="en")
model.load_adapter(LOCAL_HI_ADAPTER, load_as="hi")
model.load_adapter(LOCAL_FR_ADAPTER, load_as="fr")

# ===============================
# 6️⃣ ADD TASK ADAPTER (POS)
# ===============================
model.add_adapter("pos_task")
model.add_tagging_head("pos_task", num_labels=len(label_list))

# ===============================
# 7️⃣ TRAINING PHASE (STRICT MAD-X)
# ===============================
model.train_adapter("pos_task")
model.active_adapters = Stack("en", "pos_task") # Stack Task on top of Source Language

def compute_metrics(p: EvalPrediction):
    predictions = np.argmax(p.predictions, axis=-1)
    true_preds, true_labels = [], []
    for pred_seq, label_seq in zip(predictions, p.label_ids):
        tp, tl = [], []
        for p_i, l_i in zip(pred_seq, label_seq):
            if l_i != -100:
                tp.append(id2label[p_i]); tl.append(id2label[l_i])
        true_preds.append(tp); true_labels.append(tl)
    return {"f1": f1_score(true_labels, true_preds)}

trainer = AdapterTrainer(
    model=model,
    args=TrainingArguments(output_dir="./task_output", learning_rate=1e-4, num_train_epochs=10, per_device_train_batch_size=32, overwrite_output_dir=True, remove_unused_columns=False),
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    compute_metrics=compute_metrics
)

print("🚀 Starting Task Adapter Training on English...")
trainer.train()

# ===============================
# 8️⃣ ZERO-SHOT EVALUATION [CHANGED]
# ===============================
# Evaluates on both languages by swapping the language adapter
results = {}

for lang in ["hi", "fr"]:
    print(f"\n Zero-Shot Transfer to: {lang.upper()}")
    model.active_adapters = Stack(lang, "pos_task") # [CHANGED] The critical MAD-X swap
    
    eval_trainer = AdapterTrainer(
        model=model,
        args=TrainingArguments(output_dir=f"./eval_{lang}", remove_unused_columns=False),
        eval_dataset=dataset[f"test_{lang}"],
        compute_metrics=compute_metrics,
    )
    results[lang] = eval_trainer.evaluate()

# ===============================
# 9️⃣ FINAL SUMMARY
# ===============================
print("\n" + "="*30)
for lang, res in results.items():
    print(f"Final F1 for {lang.upper()}: {res['eval_f1']:.4f}")
print("="*30)
