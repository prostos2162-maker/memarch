"""Набір головного прогону (main5, чекпойнт step_39000/meta.json → extra.args) + рішення 16.11 — одним місцем.
Усе, що досліджено й увімкнено в головному прогоні, вмикається й тут; швидкість рахується від цього набору.

Instinct (train_tpu.py: побудова icfg з прапорців):
  --opt_scale 0.12, --lr 6e-4, --sched wsd (warmup 200)
  --opt_snr (ref 1.0, beta 0.99, floor 0.1, only light_a.,light_b.)       → на фішки не діє (так було й на TPU)
  --opt_lr_mul final.:0.25 (fix18)                                          → на фішки не діє
  --opt_card_kind (картка = вид кроку; 5 видів + синтетика = 6 карток)
  --opt_gearbox (коробка передач, damp ≥ 2.0)
  --opt_culprit ema, --opt_g_max 1.2 (fix16)
  --opt_rollback                                                            → trn/rollback.py (на рівні кроку)
  --opt_reset_gain — дія лише при resume (скидає підсилювачі карток); у свіжому стані вони й так 1
Модель/втрата:
  --inst_word (переписана відповідь: iw_rewrite), --remind 0.5 --remind_q 16 --remind_w 0.25 --remind_cand
  --remind_mask_main (fix19) --remind_blank --remind_pack (remind_mean), --attn_gain 3, --rope_pcut 256,
  --rope_anchor_top, --prev_in, --rope_doc_mask, --fish_center, --anchor_frac 0.0625
Рішення 16.11: fish_moe (послівний MoE), fish_center_skip_eos, WSD, CE fp32, заморожений стовбур на старті."""
import dataclasses

from memarch_jax import instinct

LR, WARMUP, SCHED, STEPS = 6e-4, 200, "wsd", 190735
N_CARDS = 6                      # 5 видів тексту + синтетика (як --opt_card_kind у main5)


def icfg(dtype="bf16", lr=LR):
    c = instinct.InstinctCfg(lr_peak=lr, use_pallas=False, sr=dtype == "bf16", m_bf16=dtype == "bf16", rel_cond=False)
    # rel_cond=False: rel-норми щокроку + where (значення ті самі, що з lax.cond); conditional у HLO на trn2 не
    # пускаємо (сесія 13). Великі тайлові матриці фішок і так беруть норми з того самого проходу (без cond).
    c = dataclasses.replace(c, scale=0.12)
    c = dataclasses.replace(c, snr=True, snr_ref=1.0, snr_beta=0.99, snr_floor=0.1, snr_only=("light_a.", "light_b."))
    c = dataclasses.replace(c, lr_mul=(("final.", 0.25),))
    c = dataclasses.replace(c, card_by_kind=True, cards=N_CARDS)
    c = dataclasses.replace(c, gearbox=True, err_step=False, damp=2.0)
    c = dataclasses.replace(c, g_max=1.2, culprit="ema")
    return c


def cfg_extra(remind=True):
    """Поля Cfg моделі понад те, що вже ставить bench_trn.make_cfg (трос, attn_gain, prev_in, fish_moe, skip_eos …)."""
    e = dict(inst_word=True, iw_rewrite=True, iw_random=False)
    if remind:
        e.update(remind=True, remind_w=0.25, remind_q=16, remind_tok0=1000, remind_cand=True, remind_mask_main=True,
                 remind_blank=True, remind_mean=True)
    return e


def lr_at(step, steps=STEPS, lr=LR):
    """Крок навчання за розкладом головного прогону (WSD: розгін 200 кроків, плато, охолодження останні 20%)."""
    return instinct.lr_at(step, lr, steps, warmup=WARMUP, sched=SCHED)
