# train_and_export_rules_C.py
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertTokenizerFast, BertModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import csv

# -------------------------
# Config / Hyperparams
# -------------------------
BERT_NAME = "bert-base-uncased"
NUM_RULES = 10
TOP_M = 5
TAU = 1.0
BATCH_SIZE = 16
EPOCHS = 1
LR_BERT = 2e-5
LR_RULE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 256
SAVE_RULE_CSV = "exported_rules_C.csv"

# -------------------------
# Model
# -------------------------
class DifferentiableRuleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(BERT_NAME)
        self.d = self.bert.config.hidden_size

        # rule queries
        self.rule_queries = nn.Parameter(torch.randn(NUM_RULES, self.d) * 0.1)

        # polarity weights (can be pos/neg)
        self.rule_weights = nn.Parameter(torch.randn(NUM_RULES) * 0.1)

        # classifier head
        self.classifier_head = nn.Sequential(
            nn.Linear(self.d, self.d // 2),
            nn.ReLU(),
            nn.Linear(self.d // 2, 1)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        token_embeds = outputs.last_hidden_state  # [B, T, d]

        # similarity scores
        scores = torch.matmul(token_embeds, self.rule_queries.t()) / TAU
        scores = torch.sigmoid(scores)

        # top-m pooling
        m = min(TOP_M, scores.size(1))
        topm_vals, _ = torch.topk(scores, k=m, dim=1)

        # geometric mean
        eps = 1e-8
        log_vals = torch.log(topm_vals + eps)
        rule_activation = torch.exp(torch.mean(log_vals, dim=1))

        # C方案：rule weights with polarity
        w = torch.tanh(self.rule_weights)     # [-1,1]
        y_rules_raw = torch.sum(rule_activation * w, dim=1)
        y_rules = torch.sigmoid(y_rules_raw)

        # CLS classifier
        cls_emb = token_embeds[:, 0, :]
        y_cls = torch.sigmoid(self.classifier_head(cls_emb)).squeeze(-1)

        # blend
        alpha = 0.6
        y_pred = alpha * y_rules + (1 - alpha) * y_cls
        y_pred = torch.clamp(y_pred, 0, 1)

        return {
            "y_pred": y_pred,
            "rule_activation": rule_activation
        }

# -------------------------
# Tokenizer / Data
# -------------------------
tokenizer = BertTokenizerFast.from_pretrained(BERT_NAME)

def collate_fn(batch):
    input_ids = torch.tensor([b["input_ids"] for b in batch], dtype=torch.long)
    attention_mask = torch.tensor([b["attention_mask"] for b in batch], dtype=torch.long)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.float)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

# -------------------------
# Train / Eval
# -------------------------
def train_epoch(model, loader, optimizer, scheduler=None):
    model.train()
    bce = nn.BCELoss()
    total_loss = 0

    for batch in tqdm(loader, desc="train"):
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        out = model(input_ids, attention_mask)
        y_pred = out["y_pred"]

        # losses
        loss_cls = bce(y_pred, labels)
        loss_sparsity = torch.mean(torch.sum(out["rule_activation"], dim=1))

        Q = model.rule_queries
        QQ = torch.matmul(Q, Q.t())
        I = torch.eye(QQ.shape[0]).to(DEVICE)
        loss_orth = torch.norm(QQ - I)

        loss = loss_cls + 1e-3 * loss_sparsity + 1e-3 * loss_orth

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()

        total_loss += loss.item() * input_ids.size(0)

    return total_loss / len(loader.dataset)

def eval_model(model, loader):
    model.eval()
    preds, labels_all = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="eval"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            out = model(input_ids, attention_mask)
            preds.append(out["y_pred"].cpu().numpy())
            labels_all.append(labels.cpu().numpy())

    preds = np.concatenate(preds)
    labels_all = np.concatenate(labels_all)
    pred_labels = (preds >= 0.5).astype(int)
    return (pred_labels == labels_all).mean()

# -------------------------
# Rule Export
# -------------------------
def build_vocab_embeddings(model):
    model.eval()
    tokens = list(tokenizer.get_vocab().keys())
    special = {tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token, tokenizer.unk_token}
    tokens = [t for t in tokens if t not in special]

    embs = []
    batch_size = 256

    with torch.no_grad():
        for i in range(0, len(tokens), batch_size):
            batch = tokens[i:i+batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            out = model.bert(**enc).last_hidden_state

            for b in range(out.size(0)):
                vec = out[b, 1:-1, :].mean(dim=0).cpu().numpy()
                embs.append(vec)

    return tokens, np.stack(embs)

def export_rules(model):
    Q = model.rule_queries.detach().cpu().numpy()
    w = torch.tanh(model.rule_weights).detach().cpu().numpy()

    tokens, emb = build_vocab_embeddings(model)
    Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
    En = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    sim = cosine_similarity(Qn, En)

    rows = []

    for k in range(NUM_RULES):
        pos_idx = np.argsort(-sim[k])[:20]
        neg_idx = np.argsort(sim[k])[:20]

        pos_tokens = [tokens[i] for i in pos_idx]
        neg_tokens = [tokens[i] for i in neg_idx]

        print(f"\n=== Rule {k} | weight={w[k]:.4f} ===")

        print(">> Positive tokens:")
        for t in pos_tokens:
            print(t)

        print(">> Negative tokens:")
        for t in neg_tokens:
            print(t)

        rows.append([f"rule_{k}", " ".join(pos_tokens), " ".join(neg_tokens), w[k]])

    with open(SAVE_RULE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rule_id", "pos_tokens", "neg_tokens", "weight"])
        writer.writerows(rows)

    print(f"\n✅ Rules saved to {SAVE_RULE_CSV}")

# -------------------------
# Main
# -------------------------
def main():
    print("📥 Loading IMDB...")
    ds = load_dataset("imdb")

    print("Tokenizing...")
    ds = ds.map(lambda x: tokenizer(x["text"], truncation=True, padding="max_length", max_length=MAX_LEN), batched=True)
    ds.set_format(type="python", columns=["input_ids", "attention_mask", "label"])

    train_loader = DataLoader(ds["train"], batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(ds["test"], batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = DifferentiableRuleModel().to(DEVICE)

    optimizer = AdamW([
        {"params": model.bert.parameters(), "lr": LR_BERT},
        {"params": model.rule_queries, "lr": LR_RULE},
        {"params": model.rule_weights, "lr": LR_RULE},
        {"params": model.classifier_head.parameters(), "lr": LR_RULE}
    ])

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=total_steps//10, num_training_steps=total_steps)

    best_acc = 0
    for epoch in range(EPOCHS):
        print(f"\n=== Epoch {epoch+1}/{EPOCHS} ===")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler)
        acc = eval_model(model, test_loader)
        print(f"Loss={train_loss:.4f} | Acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_model.pt")

    model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
    export_rules(model)

if __name__ == "__main__":
    main()
