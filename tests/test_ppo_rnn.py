"""Step 6 Stage 2: experiments/rl_pickup/ppo_rnn.done_trigger with the rollout's call pattern."""

import jax.numpy as jnp

from experiments.rl_pickup.ppo_rnn import DONE_STEPS, JAW_OPEN, done_trigger


def _episode(confident_from, held_from, terminal_step):
    """Steps 1..terminal_step. At step k the actor reads the pre-step state (held from step held_from on, i.e. the
    state after step held_from - 1), then, at the terminal step only, the final state. The done head is confident
    (logit +5) from step confident_from on. Returns (trig_step, trig_false)."""
    run, trig, false = jnp.array(0), jnp.array(-1), jnp.array(False)
    for k in range(1, terminal_step + 1):
        logit = jnp.array(5.0 if k >= confident_from else -5.0)
        label = jnp.array(1.0 if k >= held_from else 0.0)
        run, trig, false = done_trigger(logit, jnp.array(JAW_OPEN), label, jnp.array(True), run, trig, false,
                                        jnp.array(k - 1))
        terminal = k == terminal_step
        run, trig, false = done_trigger(logit, jnp.array(JAW_OPEN), jnp.array(1.0), jnp.array(terminal), run, trig,
                                        false, jnp.array(k))
    return int(trig), bool(false)


def test_perfect_head_fires_on_the_tenth_held_state():
    # The env ends on the 10th held step (held states after steps 1..10, read at steps 2..10 + the final state).
    trig, false = _episode(confident_from=2, held_from=2, terminal_step=DONE_STEPS)
    assert trig == DONE_STEPS and not false


def test_one_state_short_does_not_fire():
    trig, _ = _episode(confident_from=3, held_from=2, terminal_step=DONE_STEPS)
    assert trig == -1


def test_premature_head_fires_false():
    trig, false = _episode(confident_from=1, held_from=20, terminal_step=40)
    assert trig == DONE_STEPS - 1 and false


def test_run_resets_on_a_doubtful_state():
    run, trig, false = jnp.array(DONE_STEPS - 1), jnp.array(-1), jnp.array(False)
    run, trig, false = done_trigger(jnp.array(-5.0), jnp.array(JAW_OPEN), jnp.array(1.0), jnp.array(True), run, trig,
                                    false, jnp.array(0))
    assert int(run) == 0 and int(trig) == -1
