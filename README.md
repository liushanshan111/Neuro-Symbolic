# Differentiable Rule Model Training and Export Tool

A BERT-based differentiable rule model for sentiment analysis tasks. This model combines the advantages of rule learning and deep learning, automatically learning interpretable rules and exporting them in CSV format.

## Features

- **Differentiable Rule Learning**: Uses BERT encoder to learn interpretable rule patterns
- **Scheme C Implementation**: Supports rule weights with polarity (positive/negative rules)
- **Top-M Pooling**: Aggregates top-M most relevant token activations using geometric mean
- **Hybrid Prediction**: Combines rule predictions with CLS classifier predictions
- **Rule Export**: Automatically exports rules to CSV file, including positive/negative tokens and weight information

## Dependencies

```bash
torch
transformers
datasets
scikit-learn
numpy
tqdm
```

Install dependencies:
```bash
pip install torch transformers datasets scikit-learn numpy tqdm
```

## Configuration Parameters

The following hyperparameters can be adjusted at the top of the code:

| Parameter | Description | Default Value |
|-----------|-------------|---------------|
| `BERT_NAME` | BERT model name to use | `"bert-base-uncased"` |
| `NUM_RULES` | Number of rules | `10` |
| `TOP_M` | M value for Top-M pooling | `5` |
| `TAU` | Temperature parameter (for similarity calculation) | `1.0` |
| `BATCH_SIZE` | Batch size | `16` |
| `EPOCHS` | Number of training epochs | `1` |
| `LR_BERT` | BERT learning rate | `2e-5` |
| `LR_RULE` | Rule parameter learning rate | `1e-4` |
| `MAX_LEN` | Maximum sequence length | `256` |
| `SAVE_RULE_CSV` | Rule export filename | `"exported_rules_C.csv"` |

## Usage

### 1. Run Training and Export

```bash
python train_and_export_rules_C.py
```

### 2. Output Files

- **`best_model.pt`**: Best model weights based on validation set performance during training
- **`exported_rules_C.csv`**: Exported rules file containing the following columns:
  - `rule_id`: Rule ID (rule_0, rule_1, ...)
  - `pos_tokens`: Top-20 tokens positively correlated with the rule (space-separated)
  - `neg_tokens`: Top-20 tokens negatively correlated with the rule (space-separated)
  - `weight`: Rule weight (range: -1 to 1, activated via tanh)

## Model Architecture

### DifferentiableRuleModel

The model consists of the following components:

1. **BERT Encoder**: Encodes input text into token embeddings
2. **Rule Queries (rule_queries)**: Learnable rule query vectors (`NUM_RULES × hidden_size`)
3. **Rule Weights (rule_weights)**: Learnable rule weights, activated via tanh to [-1, 1] range
4. **Classifier Head**: MLP classifier based on CLS token

### Forward Propagation Flow

1. **Token Embeddings**: BERT encodes input to get token embeddings `[B, T, d]`
2. **Similarity Calculation**: Computes similarity between token embeddings and rule queries, using temperature parameter τ and sigmoid activation
3. **Top-M Pooling**: Selects top-M tokens for each rule, aggregates using geometric mean
4. **Rule Prediction**: Computes rule prediction using rule activations and weights (with polarity)
5. **CLS Prediction**: Gets prediction using CLS token through classifier head
6. **Hybrid Prediction**: Combines rule prediction (weight 0.6) and CLS prediction (weight 0.4)

### Loss Function

Total loss consists of three parts:

- **Classification Loss**: BCE loss (`loss_cls`)
- **Sparsity Loss**: Encourages sparsity in rule activations (weight: `1e-3`)
- **Orthogonality Loss**: Encourages orthogonality between rule queries (weight: `1e-3`)

## Dataset

By default, uses the IMDB movie review dataset for sentiment analysis:
- **Training Set**: 25,000 reviews
- **Test Set**: 25,000 reviews
- **Task**: Binary classification (positive/negative sentiment)

## Rule Export Mechanism

The `export_rules()` function performs the following steps:

1. **Build Vocabulary Embeddings**: Generates BERT embeddings for all non-special tokens
2. **Compute Similarity**: Computes cosine similarity between rule queries and all token embeddings
3. **Extract Top Tokens**: For each rule, extracts:
   - Top-20 positively correlated tokens (high similarity)
   - Top-20 negatively correlated tokens (low similarity)
4. **Export CSV**: Saves rule information to CSV file

## Example Output

During training, the following will be displayed:
- Training loss and test accuracy for each epoch
- Detailed information during rule export (positive/negative tokens for each rule)

Example exported CSV file:
```csv
rule_id,pos_tokens,neg_tokens,weight
rule_0,"great excellent amazing wonderful ...","terrible awful horrible bad ...",0.8234
rule_1,"love fantastic brilliant superb ...","hate boring dull disappointing ...",-0.4567
...
```

## Notes

- First run will automatically download BERT model and IMDB dataset
- GPU acceleration is recommended for training (CUDA auto-detected)
- Hyperparameters can be adjusted based on task for better performance
- Number of rules (`NUM_RULES`) affects model complexity and interpretability

## Code Structure

```
train_and_export_rules_C.py
├── Config/Hyperparameters
├── DifferentiableRuleModel (Model Definition)
├── Data Processing (tokenizer, collate_fn)
├── Training Function (train_epoch)
├── Evaluation Function (eval_model)
├── Rule Export Functions (export_rules, build_vocab_embeddings)
└── Main Function (main)
```
