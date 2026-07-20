# c1_corpus_round2.jsonl is NOT in this repo (442 MB > GitHub's 100 MB file limit)

The 432,142-passage round-2 corpus the notebook retrieves from. Obtain it either way:
- **Kaggle dataset:** upload it, or use the copy the notebook attaches (`*/bh-corpus-round2`).
- **Rebuild:** it is the 0.913 corpus (v3 superset + BCS/lit/idiom additions); see the team's
  corpus-build scripts. The FAISS index over it is produced by `asset_builders/build_faiss_index.py`.
