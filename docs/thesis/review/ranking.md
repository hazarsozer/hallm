# Aggregate ranking (Borda: 15 for 1st … 1 for 15th; 8 rankers, own questions excluded)

| rank | id | score | votes | from | question |
|---|---|---|---|---|---|
| 1 | Q073 | 71 | 7 | scaling | Your flagship 124M run tests the question you abandoned in September. Where is the iso-storage baseline at 124M? |
| 2 | Q093 | 71 | 7 | statistics | In the 80k p-hop re-run, looping beats W+Wᵀ by 9.1, 9.2 and 9.1 points. How is a spread of 0.1 points possible? |
| 3 | Q137 | 65 | 6 | scaling | Your own LR probe shows A2 *improves* at 2× the learning rate while A0 degrades. Why is A2's optimum not bracketed, and why was there no LR check at a |
| 4 | Q015 | 61 | 5 | compression | Your int4 RTN baseline loses 24% at 124M. Is that the method or your quantizer? |
| 5 | Q140 | 51 | 5 | scaling | Levels off near 15%" is your headline, but it was not pre-registered. Isn't a plateau exactly what a Chinchilla-form L(N, D) predicts for a model with |
| 6 | Q125 | 43 | 3 | theory | Per stored parameter, your own numbers say W+Wᵀ gets *less* efficient with scale. Does "the cost shrinks with scale" survive that normalisation? |
| 7 | Q095 | 40 | 3 | scaling | Your "price on capacity" of 0.24–0.29% per 1% storage removed is just the dense model's own price. Doesn't that mean the second use of W (the Wᵀ path) |
| 8 | Q016 | 40 | 5 | statistics | Your one out-of-sample test of the size trend failed. Why do you still call the cost 'predictable'? |
| 9 | Q123 | 36 | 3 | theory | The column-space argument, stated correctly, points the other way. What does it actually prove? |
| 10 | Q139 | 36 | 4 | course | What did you design? This reads like a research study."** Severity 5. |
| 11 | Q115 | 32 | 4 | compression | In A2 the shared matrix is grouped along its stored last dimension. For the Wᵀ role, the groups then run along the output dimension. Did you check tha |
| 12 | Q010 | 31 | 3 | systems | Your one win for W+Wᵀ (P2 at 124M, +7.93%) rests on symmetric, zero-point-free, g128 RTN int4 with 15 levels. Why should I believe any real int4 forma |
| 13 | Q072 | 27 | 4 | statistics | You borrow ε = 0.24, the standard error of a three-seed *mean*, and apply it to *single-seed* 124M values. Why is that the right noise band? |
| 14 | Q103 | 25 | 5 | theory | Your stated reason for dropping $1/\sqrt{2L}$ is wrong. Why handicap the baseline? |
| 15 | Q113 | 23 | 3 | compression | Your ViT study runs exactly in the under-trained, capacity-bound regime where your own hypothesis says W+Wᵀ should lose. How can it rule out the domai |
| 16 | Q042 | 20 | 5 | halvit | Your best W+Wᵀ variant, attention-only sharing at L10, ties the unshared L8 at equal storage (+0.16%, sign |
| 17 | Q018 | 20 | 2 | theory | Your tied FFN can only represent gradient fields. Why is that not in the report? |
| 18 | Q102 | 19 | 4 | outsider | Your advisor is a co-author of HaLViT. The report never says so. How did you keep the evaluation independent, |
| 19 | Q039 | 18 | 2 | halvit | Where does 'about one point of top-1 at 2× compression' for HaLViT come from? Is that a controlled |
| 20 | Q035 | 16 | 2 | halvit | Your ViTs reach 39–41% top-1 after 10 epochs at 112 px with crop and flip only. You show yourselves that |
| 21 | Q013 | 14 | 1 | course | Did you use generative AI to write this report?"** Severity 5 (policy). |
| 22 | Q004 | 14 | 1 | compression | Did you verify your W+Wᵀ implementation against HaLViT's own code and setting? |
| 23 | Q023 | 13 | 2 | statistics | After the first ViT pass failed its gate, you changed the dataset until the gate passed. How is that different from a forking path? |
| 24 | Q083 | 13 | 2 | scaling | The 124M run uses a 43× larger batch with the *same* peak LR as the pilot. Its first point is 3,794 steps, 700 of them warmup. Isn't the 30% cost at 1 |
| 25 | Q028 | 13 | 2 | statistics | The ViT study is one seed. Its pre-registered follow-up trigger fired, and the six runs were not launched. On that basis you conclude 'the language ne |
| 26 | Q022 | 12 | 2 | halvit | Your own Table 5-10 says the rotation share of a W+Wᵀ FFN is exactly zero: Wᵀ GELU(Wz) has a symmetric |
| 27 | Q114 | 12 | 3 | scaling | Your size axis is depth, and neither arm uses GPT-2's 1/√(2L) residual scaling. How do you know the cost falls because A2 gets better with depth, and  |
| 28 | Q067 | 12 | 1 | statistics | Your pre-registered 124M verdict is 'shrinks'. Your abstract, contributions and conclusions headline 'levels off near 15%'. Which one is the finding? |
| 29 | Q001 | 11 | 1 | theory | The Conclusions and the Discussion disagree on the data-reuse mechanism. Which one is your answer? |
| 30 | Q098 | 10 | 1 | scaling | The only comparison W+Wᵀ wins rests on round-to-nearest int4 costing your long-trained unshared 124M model 24%. Is that a property of over-training, o |
| 31 | Q120 | 9 | 1 | outsider | The 124M int4 result is the only comparison W+Wᵀ wins, and it relies on a naive quantizer (RTN) that you |
| 32 | Q084 | 8 | 1 | theory | A price on capacity": is this a theory or a ratio of three points? |
| 33 | Q144 | 7 | 1 | theory | Is the −1.28 points per doubling a size effect or a depth effect? Theory says depth. |
| 34 | Q079 | 7 | 2 | outsider | You claim W+Wᵀ loses to the unshared model at equal storage 'in language, on p-hop reasoning and in |
| 35 | Q062 | 7 | 1 | systems | The shared model degrades 61% at int4. Did you check whether that is the group axis? A group of 128 along W's last dimension runs along the reduction  |
| 36 | Q080 | 6 | 2 | halvit | You thank the HaLViT authors for their code, and you had A100 hours. Why did you never run HaLViT's own code |
| 37 | Q071 | 6 | 1 | statistics | Could A2's int4 fragility be an artefact of how you group the shared matrix rather than of sharing itself? |
| 38 | Q131 | 6 | 1 | outsider | What exactly did each of you build, and what came from the advisor's group? The report thanks Ahmet Nuri |
| 39 | Q058 | 5 | 1 | outsider | Your ViTs reach 31–41% top-1 on ImageNet. HaLViT reaches 78.8%. How can a 40%-accuracy vision model tell you |
| 40 | Q017 | 5 | 1 | outsider | Who is the user? Sharing saves only stored weights: same compute, same KV cache, and at 124M the saving is |
| 41 | Q118 | 4 | 1 | scaling | One seed at 124M, with a noise band borrowed from a cosine, 12k-batch, 50M-parameter study. Why is that ε valid at 3,794 steps, and why not a second s |
| 42 | Q044 | 4 | 1 | statistics | The optimizer-steps alignment ignores your own WSD offset. Does it survive it? |
| 43 | Q026 | 4 | 2 | systems | Your FineWeb-Edu test split sits 8.4% above validation, cause unknown, and every 124M number uses that split. How do you know your evaluation pipeline |
| 44 | Q104 | 4 | 1 | halvit | You treat the one W+Wᵀ win, int8-shared over RTN-int4-unshared at 124M, with 'a better int4 quantizer may take |
| 45 | Q068 | 3 | 1 | statistics | In Experiment 3 you call extrapolating the size line to 2% 'not sound'. In Experiment 14 you extrapolate a three-point slope to 'would not reach 2% in |
| 46 | Q128 | 3 | 1 | outsider | Tying a matrix to its transpose is old: tied-weight autoencoders, RBMs, and in language models the tied |
| 47 | Q130 | 1 | 1 | scaling | You have every branch base stored. Why not test whether the plateau is a cooldown artifact: longer cooldown, decay to zero instead of 0.1× peak? |
| 48 | Q112 | 1 | 1 | compression | How do you relate to MobileLLM, which reported at the same 125M scale that block-wise weight sharing improves accuracy at fixed storage? |
| 49 | Q105 | 1 | 1 | halvit | Does HaLViT-T²'s block contain unshared components between W and Wᵀ, as PVT-style blocks do (convolutional |
