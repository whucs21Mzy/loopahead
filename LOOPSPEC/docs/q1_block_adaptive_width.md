# Adaptive q1 block width (experimental)

Set `LOOPSPEC_Q1_BLOCK_ADAPTIVE_WIDTH=1` to let committed q1 blocks trim one
tail node when recent final-endpoint results at that same width repeatedly
reject the tail. This option is disabled by default.

The policy learns only from final block verification. It never treats q2/q3
predictions as acceptance evidence: the chosen prefix is still checked by the
q4/final endpoint and the final correction token is committed normally. After
seven narrowed width selections, the next selection probes the original width
so newly learned ECHO paths can recover. The configured minimum block width is
never violated.

Trimming one node removes three block target rows in the four-stage Ouro path:
one q2 suffix row plus one row each at q3 and q4. It may also defer that token
to a later pipeline step, so fewer target rows do not guarantee higher tok/s.
Compare identical prompts with the option off/on and verify output hashes. The
metrics `q1_block_adaptive_width_calls`, `q1_block_adaptive_rows_saved`, and
`q1_block_adaptive_width_probes` report whether the policy actually engaged.

On six paired `mixed` requests of 3072 tokens (two rounds, 16-node depth-6
tree), the adaptive arm narrowed 56 of 1644 block calls, saved 168 target
rows, and made eight full-width probes. All six output-ID sequences matched
the fixed-width arm. Aggregate decode speed was 138.4 versus 135.7 tok/s,
but pipeline cycles increased from 10826 to 10880. The approximately 2%
speed difference is too small to establish a stable benefit across GPUs;
the option remains off. Results are under
`results/q1_block_adaptive_width_ab_20260927_metricsfix/`.
