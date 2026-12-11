# Phase 3 cluster describer prompt. One Sonnet agent per batch file wrote out_k<K>_batch<N>.jsonl, which were
# merged into runs/phase3/<tag>/cluster_desc/desc_k<K>.json. Run 12-03, 22:21 to 23:31 PST, as in-session
# Claude Code subagents: 104 launches for 97 batch files (3 scorers x k = 256 and 1024).
#
# This text was not saved at the time. It was recovered on 12-10 from that night's Claude Code session log
# (session 112d51fa) and is the launch prompt verbatim, with the per-batch values replaced by placeholders:
# {BATCH_PATH}, {OUT_PATH}, {K}, {OUT_NAME}
#
# It is the text that wrote 62 of the 97 batches, including every Llama and OLMo k = 256 batch. Six other
# variants ran that night. All seven have the Task paragraph, the output keys and the type meanings word for
# word; they differ only in mechanics:
#   Qwen k=256 batches 3-10 and Qwen k=1024 batches 1-5: this text without the sentence "Do this work yourself:
#       do not launch sub-agents or background tasks."
#   Qwen k=256 batches 1-2: also without that sentence; the input line added "(about N lines, M clusters)";
#       "How to read: the file is longer than one Read call returns."; last line "When finished, reply with
#       exactly one line: ...".
#   Llama k=1024 batches 10-26: output written in parts (append the lines every few clusters).
#   OLMo k=1024 batches 4, 6, 9 (retries after failed attempts): append after each chunk with a short shell
#       heredoc, a cap on clusters per tool call, and "Do not read other output files in the directory".
#   One further OLMo k=1024 launch (batch 6) was superseded by its retry.
# An earlier exploration on 12-02 used a different schema (six types) on other clusters and wrote none of
# these files.

You are labelling clusters of sparse-autoencoder (SAE) latents from a language model. Do this work yourself: do not launch sub-agents or background tasks.

Input file: {BATCH_PATH}
Each cluster starts with a header line `=== CLUSTER <id> (<n> latents) ===`, followed by one line per latent: `#<latent id>: <tokens>`. The tokens are the output tokens that latent's direction most promotes (a lens label); they can be multilingual, noisy, or fragments.

Task: for EVERY cluster in the file, read ALL of its latent lines (do not skim or sample) and describe the cluster AS A WHOLE: what its latents have in common across the whole cluster, not just the most striking ones.

How to read: the file is several thousand lines. Read it completely in sequential chunks with the Read tool's offset/limit (for example 1,500 lines at a time) until you reach the end.

Output: write one JSON object per cluster, one per line, to {OUT_PATH} with exactly these keys:
{"k": {K}, "cluster": <id as integer>, "theme": "<short phrase, at most 15 words>", "subthemes": ["2 to 5 short phrases"], "type": "topic" | "stance" | "format" | "junk", "coherence": "high" | "medium" | "low"}
Type meanings: topic = semantic content / subject matter; stance = sentiment, attitude, evaluation; format = punctuation, formatting, code syntax, tokenization artifacts; junk = no coherent pattern.
Every cluster in the input must appear exactly once. Do not use web tools and do not send any email or contact information anywhere.

Your final reply must be exactly one line and nothing else (no summary of findings): `done {OUT_NAME}: <number of clusters written>`
