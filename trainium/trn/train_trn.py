"""Тренування memarch («Lewi Accretion», 12B) на AWS Trainium2 (trn2.48xlarge, 64 ядра) — крок v2 (trn/meshstep2.py).

Набір головного прогону main5 — ДОСЛІВНО з аргументів чекпойнта (meta.json пакета старту: Instinct snr/коробка
передач/картка за видом/lr_mul/culprit ema/g_max/відкатник; inst_word переписана відповідь; голки fix19; WSD) +
рішення 16.11 (fish_moe 2 фішки на слово, skip_eos, CE fp32, заморожений стовбур).

Старт: пакет trn/make_init.py з ckpt_v6_39000 (ваги стовбура, tau, стан даних і нагадувань, аргументи) + нові фішки
(128 × MoE, down = 0 → нульовий внесок на старті, як у рішенні 16.11). Дані — той самий корпус (S3), позиція даних —
з чекпойнта (документи після кроку 39000).

Чекпойнти: trn/ckpt_trn.py — у сховище (S3) у фоні кожні --ckpt_every_s с (знімок незмінних масивів кроку, без
паузи тренування) + негайно за попередженням AWS про забирання spot; відновлення (--resume) — з найновішого повного.
Eval кожні --eval_every кроків: втрата з фішками і без (fish_gain = без − з), втрата перших 128 слів документа,
на held-out наборах mix/code/uk (як train_tpu). Сторожі: fish_gain ≤ --fish_gain_min після --fish_gain_warm кроків
фішок → зупинка; середня швидкість < --min_tok_s після розігріву → зупинка (обидва: чекпойнт, файл STOP, код виходу 3).
Живі логи: --log (jsonl, на trn2 /data/log синхронізує сторож у S3 кожні 30 с).

Злиття 18.11 (усе за прапорцями; набір перевірки — launch/launch_trn2.py --job check2):
  r3 (фікси фішок, стенд D:/ai/memarch/_tmp/r3): --fish_out_cap 1.5 --fish_out_cap_p 2 --fish_out_cap_ref mid (межа rms
     дельти фішок на слово; EMA межі — на ядрах, у програмі Instinct prep), --fish_bos_frac 0.25, --opt_lr_mul
     "fish.:0.25,final.:0.25", --opt_gear_cap "fish.up:0.25,fish.norm:0.25", eval-набір «eos» (--eval_eos 1),
     skip_eos (main5), стовбур заморожений, --rollback 0 (відкатник вимкнено на цьому етапі).
  copy_diag: --mix_ctx 1 [--mix_ctx_init trn/data/gate_g1.npz] — вага суміші від стану слова σ(mix_w[k,bk]+hn·mix_u);
     mix_u вчиться з фішками (градієнт у хвості, окремий тензор Instinct); старт — навчені G1 (mix_w і u).
  стовбур t1f (--variant t1f / t1f_tail_compact), B=2 (--B 2: цикл по рядках у увазі й тросі, --fish_no_remat
     --fish_fast_cumsum), лише повна точність (bf16-прапорці фішок вимкнені).
  --fish_fast_bwd: VJP фішок з накопиченням f32 і спеціалізацією шару біля замороженого стовбура.
  --fish_local_norm: нормування та його VJP на ядрах фішок першого шару. --fish_save_ye: зберегти f32 вихід до gate.
  --fish_reuse_gnorm: діагностика норм із сум квадратів, які вже обчислює Instinct.
  Сторожі: швидкість (--min_tok_s), fish_gain ≤ --fish_gain_min, і --guard_fall: fish_gain на eos або mix падає
     два eval поспіль → чекпойнт, STOP з причиною, код 3 (питання до Стефана). --guard_mode observe — лише подія guard."""
import os as _os_early
for _k, _v in (("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2"), ("NEURON_LOGICAL_NC_CONFIG", "2")):  # 05.12 setenv-race: задати до старту будь-яких потоків
    _os_early.environ.setdefault(_k, _v)

import argparse
import dataclasses
import json
import os
import queue
import sys
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="пакет старту (тека або s3://…/) — trn/make_init.py")
    ap.add_argument("--data_root", required=True, help="корінь токенів: s3://…/tokens або локальна тека")
    ap.add_argument("--store", required=True, help="сховище чекпойнтів цього прогону: s3://…/runs/<назва> або тека")
    ap.add_argument("--work", default="/data/work", help="локальна тека: кеш корпусу, пакет старту")
    ap.add_argument("--shm", default="/dev/shm/memarch_ckpt", help="RAM-диск для запису/читання чекпойнтів")
    ap.add_argument("--log", default="")
    ap.add_argument("--size", default="full", choices=["full", "small"])
    ap.add_argument("--mesh", type=int, default=64)
    ap.add_argument("--E", type=int, default=128)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--variant", default="s1f", help="bench2.VARIANTS: s1 | s1f | s1r (s1r — лише з «так» Стефана)")
    ap.add_argument("--split", type=int, default=1, help="1 — розщеплений стовбур (сесія 12), 0 — один блок")
    ap.add_argument("--stats_every", type=int, default=50, help="статистики хвоста й норми градієнтів кожні N кроків")
    ap.add_argument("--rope_stats_every", type=int, default=250,
                    help="повний стовбур (статистика троса rope_share, +367 мс) кожні N кроків; решта — розщеплений")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=1)
    ap.add_argument("--ckpt_every_s", type=float, default=240.0)
    ap.add_argument("--ckpt_keep", type=int, default=2)
    ap.add_argument("--trunk_opt_init", default="",
                    help="п.18: пакет стану Instinct СТОВБУРА (python -m trn.trunk_opt; тека або s3://…/) — тримається на хості "
                         "в state['trunk_opt'] і пишеться в чекпойнти до розморожування (trn/trunk_opt.py); '' — як було")
    ap.add_argument("--unfreeze_trunk", type=int, default=0,
                    help="25.11: 1 — розморозити стовбур (бекворд стовбура в meshstep2, Instinct стовбура в тих самих таблицях; "
                         "стан — з чекпойнта/--trunk_opt_init/нуля → --trunk_dry сухих кроків → передача --unfreeze_gear). "
                         "0 — як було (побітово)")
    ap.add_argument("--trunk_dry", type=int, default=24, help="сухих кроків стовбура перед першим оновленням (стан без оновлення ваг)")
    ap.add_argument("--unfreeze_gear", type=int, default=0, help="передача коробки стовбура в мить розморожування (0 = 0.25×)")
    ap.add_argument("--trunk_lr_mul", type=float, default=1.0,
                    help="з --unfreeze_trunk: множник lr кроку стовбура (тести ПК: 0.5 — та сама якість, fish_gain вищий)")
    ap.add_argument("--trunk_fish_boost", type=float, default=0.0,
                    help="з --unfreeze_trunk: градієнт у стовбур ЧЕРЕЗ фішки ×(1+α) (тести ПК: α=0.3 тримає fish_gain); 0 — чистий градієнт")
    ap.add_argument("--resume", type=int, default=1, help="1 — продовжити з найновішого повного чекпойнта сховища")
    ap.add_argument("--max_steps", type=int, default=0, help=">0 — зупинитись після стількох кроків цього запуску")
    ap.add_argument("--max_minutes", type=float, default=0.0, help=">0 — зупинитись (з чекпойнтом) після хвилин")
    ap.add_argument("--fish_warmup", type=int, default=200, help="розгін lr нових фішок (кроків від старту фішок)")
    ap.add_argument("--lr", type=float, default=0.0, help=">0 — пік lr замість main5 (6e-4)")
    ap.add_argument("--fish_gain_min", type=float, default=0.0)
    ap.add_argument("--fish_gain_warm", type=int, default=2000, help="кроків фішок до першої перевірки fish_gain")
    ap.add_argument("--min_tok_s", type=float, default=0.0, help=">0 — сторож швидкості (на тренуванні 500000)")
    ap.add_argument("--speed_warm", type=int, default=20)
    ap.add_argument("--speed_window", type=int, default=50)
    ap.add_argument("--synth", default="full", choices=["full", "off", "short"],
                    help="синтетичні кроки main5 (5%%): full — щільні епізоди в рядках повної довжини (форма кроку та "
                         "сама); off — без них; short — короткі рядки як на TPU (кожна довжина — окрема компіляція)")
    ap.add_argument("--fish_bos_frac", type=float, default=0.0)
    ap.add_argument("--opt_lr_mul", default="", help='напр. "final.:0.25,fish.:0.25"; порожньо — як main5')
    ap.add_argument("--opt_gear_cap", default="", help='r3: "fish.up:0.25,fish.norm:0.25" — стеля множника передачі')
    ap.add_argument("--fish_out_cap", type=float, default=0.0, help="r3: межа rms дельти фішок (1.5)")
    ap.add_argument("--fish_out_cap_p", type=float, default=1.0, help="r3: степінь гасіння понад межу (2)")
    ap.add_argument("--fish_out_cap_ref", default="all", choices=("all", "mid"))
    ap.add_argument("--fish_out_cap_beta", type=float, default=0.98)
    ap.add_argument("--eval_eos", type=int, default=1, help="eval-набір «eos»: рядки суміші, що починаються з EOS")
    # --- 25.11: експозиція фішок (trn/fish_load.py). Без прапорців — крок побітово як було.
    ap.add_argument("--fish_bal_lr", type=float, default=0.0,
                    help=">0 — зміщення вибору фішок за навантаженням (aux-free, fishsplit.bal_update), крок у логітах на крок "
                         "(рекомендовано 0.002); навантаження ядер їде на хост вектором av кожен крок → лог фішок точний")
    ap.add_argument("--fish_refill", type=int, default=0, help=">0 — раундів дозаповнення: слово, якому місткість ядра відмовила, бере наступну найкращу вільну фішку (рекомендовано 4)")
    ap.add_argument("--fish_bal_syn", type=int, default=1, help="1 — окремий рядок зміщення для синтетичних кроків")
    ap.add_argument("--fish_load_log", type=int, default=1, help="лог експозиції фішок (лише хост): подія fish_load")
    ap.add_argument("--fish_load_every", type=int, default=500, help="подія fish_load кожні N кроків (+ на кожному eval)")
    ap.add_argument("--fish_starve_thr", type=float, default=0.25, help="голодна фішка: накопичена частка < thr × середньої")
    ap.add_argument("--fish_ema", type=float, default=0.0, help=">0 — EMA ваг фішок і роутера з цією β (напр. 0.999)")
    ap.add_argument("--fish_ema_every", type=int, default=20,
                    help="оновлення EMA кожні K кроків (a = β^K); perf_sim trn2 на оновлення: bf16 6.47 мс, f32 4.25 мс")
    ap.add_argument("--fish_ema_dtype", default="bf16", choices=("bf16", "f32"),
                    help="bf16 — стохастичне округлення (+0.4 ГБ/ядро, +25.5 ГБ у чекпойнті); f32 — +0.8 ГБ/ядро, +51 ГБ")
    ap.add_argument("--fish_ema_eval", type=int, default=1, help="1 — eval друкує ще й метрики EMA (поля *_ema)")
    ap.add_argument("--fish_ema_eval_every", type=int, default=1000,
                    help="метрики EMA на eval кожні N кроків (ще фішки і хвіст на набір; 0 — на кожному eval)")
    ap.add_argument("--fish_ema_ckpt", type=int, default=1, help="1 — EMA в чекпойнті (resume без втрати EMA)")
    ap.add_argument("--rollback", type=int, default=0, help="відкатник Instinct (main5); на етапі r3 — вимкнено (0)")
    ap.add_argument("--mix_ctx", type=int, default=0, help="copy_diag: вага суміші від стану слова (mix_u з фішками)")
    ap.add_argument("--old_shards", default="", help="JSON {джерело: [шматки]} на момент старого чекпойнта (19.11)")
    ap.add_argument("--no_reread", type=int, default=1,
                    help="1 — дочитане джерело не починає нове коло, а випадає з суміші (data.NO_REREAD; Стефан 19.11 «я проти перечитування»)")
    ap.add_argument("--lr_steps", type=int, default=612000,
                    help=">0 — довжина розкладу WSD (охолодження останні 20%%) замість main5.STEPS=190735; 612000 ≈ 53250 + 293B/524288 — охолодження майже в кінці (Стефан 25.11)")
    ap.add_argument("--data_refresh_s", type=float, default=600.0, help="перечитувати список шматків кожні N с (0 — ні)")
    ap.add_argument("--trunk_attn_r", type=int, default=2, help="4 — увага стовбура блоками window/4 (trunk_fast_r4; та сама математика, менше замаскованих оцінок)")
    ap.add_argument("--ptr_copy", type=int, default=0, help="1 — кандидат копіювання з уваги/троса (ptr_copy)")
    ap.add_argument("--ptr_gate_learn", type=int, default=0,
                    help="1 — довіра суміші для позицій лише з вказівником: mix_w[0,bk] + κ·θ[bk], θ = mix_u[d:] вчиться (старт 0)")
    ap.add_argument("--ptr_gate_lr_mul", type=float, default=30.0, help="κ — множник кроку θ для --ptr_gate_learn")
    ap.add_argument("--mix_ctx_init", default="", help="npz з G1_mw (3,7) і G1_u (d,) — навчена вага суміші (старт)")
    ap.add_argument("--B", type=int, default=1, help="рядків на ядро (2 — B=2: цикл по рядках у увазі й тросі)")
    ap.add_argument("--row_loop", type=int, default=-1, help="-1 — увімкнено при B>1; 0/1 — примусово")
    ap.add_argument("--fish_no_remat", action="store_true", help="зберігати relu(a) фішок до fish_bwd (B=2: так)")
    ap.add_argument("--fish_fast_cumsum", action="store_true", help="2-рівнева причинна сума центрування фішок")
    ap.add_argument("--fish_fast_bwd", action="store_true", default=argparse.SUPPRESS,
                    help="fish_bwd з накопиченням f32, спеціалізований для замороженого стовбура")
    ap.add_argument("--fish_save_ye", action="store_true", default=argparse.SUPPRESS,
                    help="зберігати f32 вихід фішки до gate для градієнта роутера (з --fish_fast_bwd)")
    ap.add_argument("--fish_local_norm", action="store_true", default=argparse.SUPPRESS,
                    help="рахувати нормування та градієнт norm першого шару на ядрах фішок (з --fish_fast_bwd)")
    ap.add_argument("--fish_pipe_a2a", action="store_true", default=argparse.SUPPRESS,
                    help="all_to_all фішок окремо по локальних експертах для перекриття з матмулами (ті самі дані)")
    ap.add_argument("--fish_route_hw", action="store_true", default=argparse.SUPPRESS,
                    help="роутер фішок: логіти h·w bf16-матмулом (f32-накопичення), ×inv_r після")
    ap.add_argument("--fish_nki_dup", action="store_true", default=argparse.SUPPRESS,
                    help="шар 0 bwd: dr2→da→d_up одним NKI-ядром (з --fish_dnorm_dup --fish_save_ye --fish_no_remat)")
    ap.add_argument("--fish_ddn_f8lo", action="store_true", default=argparse.SUPPRESS,
                    help="d_down: hi bf16 + lo fp8 e4m3 (масштаб 2^k), накопичення f32, ~1.5 матмула (з --fish_fast_bwd)")
    ap.add_argument("--fish_ddn_x1", action="store_true", default=argparse.SUPPRESS,
                    help="d_down: f32-операнд одним bf16 (RNE), накопичення f32, 1 матмул (з --fish_fast_bwd)")
    ap.add_argument("--fish_ddn_x2", action="store_true", default=argparse.SUPPRESS,
                    help="d_down: f32-операнд як hi+lo bf16 (16 біт), накопичення f32 (з --fish_fast_bwd)")
    ap.add_argument("--fish_ddn_x3", action="store_true", default=argparse.SUPPRESS,
                    help="d_down: f32-операнд точно розкладено на три bf16, накопичення f32 (з --fish_fast_bwd)")
    ap.add_argument("--fish_dnorm_dup", action="store_true", default=argparse.SUPPRESS,
                    help="шар 0: градієнт norm з d_up (Σ_h up·d_up / norm) без матмулу d_xe (з --fish_local_norm)")
    ap.add_argument("--fish_xe_word", action="store_true", default=argparse.SUPPRESS,
                    help="шар 0: xe=(xg·norm)→bf16 на ядрі слів, обмін bf16 замість f32 (з --fish_dnorm_dup)")
    ap.add_argument("--fish_in_split", action="store_true", default=argparse.SUPPRESS,
                    help="шар 0: вхід фішок окремими обмінами, вхід фішки 1 під матмулами фішки 0 (з --fish_xe_word)")
    ap.add_argument("--fish_y_bf16w", action="store_true", default=argparse.SUPPRESS,
                    help="шар 0: вихід фішки по мережі в bf16, сума двох фішок у f32 (з --fish_xe_word)")
    ap.add_argument("--fish_reuse_gnorm", action="store_true", default=argparse.SUPPRESS,
                    help="використати норми градієнтів Instinct у статистиках фішок без повторної редукції")
    # --- зведення 21.11: прискорення кроку (усе вимкнено за замовчуванням; без прапорців — побітово як було)
    ap.add_argument("--trunk_env", type=int, default=0,
                    help="1 — прапорці стовбура ptr_copy (fast_flags.TRUNK_ENV: RCE=2 RS5=2 R4P NDP RAM … RIX)")
    ap.add_argument("--opt_nki", type=int, default=0, help="1 — NKI-ядра Instinct для фішок (RNK=1; RNK_FUSE = RNK); 2 — рекомендований набір агента оптимізатора (fast_flags.OPT_REC_ENV)")
    ap.add_argument("--fast_env", default="", help='окремі прапорці "K=V,…" (fast_flags.KNOWN_ENV), поверх наборів')
    ap.add_argument("--tail_opt", default="", choices=("", "v2", "v3", "v4", "v5", "v6"),
                    help="хвіст: v2 — block3_opt + onepass CE + qkv_bwd_pack; v3 — v2 + NKI (block3_nki, tail_ce_nki); "
                         "v4 — v3 + статичні ядра (TNS=3) + готові W.T голови для CE + qkv назад bf16-входами; "
                         "v5 — v4 + o/up/down назад bf16-входами + DMA-транспонування в ядрах (TNX=1); "
                         "v6 — v5 + bf16-множники P·V/dS/P з f32-накопиченням в ядрах уваги (TNA=1)")
    ap.add_argument("--tail_ce_rare", default="", choices=("", "nki", "v2"),
                    help="рідкісний CE хвоста (onepass): '' — як tail_ce_nki; nki — NKI-ядро; v2 — chunk_ce_frozen_w")
    ap.add_argument("--fast_all", type=int, default=0,
                    help="1 — усе разом: --trunk_env 1 --opt_nki 1 --tail_opt v3 і всі прапорці фішок "
                         "(fast_bwd, no_remat, reuse_gnorm, save_ye, local_norm, pipe_a2a, fast_cumsum)")
    ap.add_argument("--unfrz_fast", type=int, default=-1,
                    help="04.12: фінальний 10-NEFF Hyperop набір розмороженого стовбура (fast_flags.UNFRZ_FINAL_ENV, "
                         "RHC=0, RHU=1, 0 урізань). -1 (типово) — авто-увімкнено при --unfreeze_trunk 1 і --fast_all 1; 0 — вимкнути")
    ap.add_argument("--guard_fall", type=int, default=1,
                    help="сторож: fish_gain на eos або mix падає два eval поспіль → зупинка й питання до Стефана")
    ap.add_argument("--guard_fall_warm", type=int, default=0, help="кроків фішок до першої перевірки падіння")
    ap.add_argument("--guard_fall_eps", type=float, default=0.002, help="падіння = менше попереднього більш ніж на eps (Стефан 25.11: 0.002)")
    ap.add_argument("--guard_mode", default="stop", choices=("stop", "observe"),
                    help="observe — сторожі лише пишуть подію guard (перевірочна сесія), stop — зупинка")
    ap.add_argument("--until_fish_steps", type=int, default=0, help=">0 — зупинитись, коли кроків фішок ≥ цього")
    ap.add_argument("--diag_coll", type=int, default=1,
                    help="самоперевірка колективів на залізі (psum/all_gather/pmean на довжинах prep) перед циклом")
    ap.add_argument("--diag_chip", type=int, default=-1,
                    help="-1 — як --diag_coll; 1/0 — розширена перевірка ризиків на залізі trn/chip_check перед циклом")
    ap.add_argument("--loss_tol", type=float, default=1e-3,
                    help="сторож: |втрата Instinct на пристрої − втрата з тих самих векторів на хості| ≤ tol·|хост|")
    ap.add_argument("--final_ckpt", type=int, default=1, help="0 — без чекпойнта в кінці (перевірочна сесія: економія часу)")
    ap.add_argument("--guard_test_seq", default="", help="ЛИШЕ тест сторожа на ПК: fish_gain eos/mix для сторожа з цього списку")
    ap.add_argument("--compare_modes", type=int, default=2, help="кроків із часом фаз у кожному режимі стовбура на старті")
    ap.add_argument("--perf_diag", type=int, default=0, help=">0 — діагностика часу кроку (trn/perf_diag) на N кроках кожного режиму перед циклом")
    ap.add_argument("--fish_diag", type=int, default=0,
                    help=">0 — перед циклом 1 крок із перевіркою прискорень фішок шару 0 проти еталона (trn/fish_diag), повторів часу N")
    ap.add_argument("--perf_iso_reps", type=int, default=5, help="perf_diag: повторів кожної програми окремо")
    ap.add_argument("--perf_inspect_dir", default="", help="perf_diag: тека профілю пристрою (nrt_inspect, якщо є в libnrt)")
    ap.add_argument("--perf_exit", type=int, default=1, help="perf_diag: 1 — вийти після діагностики (без циклу й чекпойнта)")
    ap.add_argument("--perf_nofast", type=int, default=1,
                    help="perf_diag з --fast_all: ще набір БЕЗ прискорень у тому самому процесі (свої програми, компіляція паралельно)")
    ap.add_argument("--ls_cache_s", type=float, default=0.0,
                    help=">0 — кеш списків шматків у процесі (с) + паралельне заповнення/завантаження eval-шматків на старті")
    ap.add_argument("--data_wait_max_min", type=float, default=60.0,
                    help="сховище даних недоступне і ЖОДНЕ джерело не дає даних стільки хвилин → чекпойнт і зупинка (машина коштує грошей)")
    ap.add_argument("--prep_threads", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mix_file", default="", help="JSON-файл {джерело: вага} (відносно кореня репо)")
    ap.add_argument("--mix", default="", help="JSON {джерело: вага} (лише тести на ПК)")
    args = ap.parse_args()
    global _NOFAST_ARGS
    _NOFAST_ARGS = argparse.Namespace(**vars(args)) if args.fast_all else None   # perf_diag: набір без прискорень
    _orig_tail_opt = args.tail_opt
    if args.fast_all:
        from memarch_jax import fast_flags as _ff
        args.trunk_env, args.opt_nki = 1, max(1, args.opt_nki)
        args.tail_opt = args.tail_opt or "v3"
        for k in _ff.FISH_FLAGS:
            setattr(args, k, True)
    _use_uf = bool(args.unfreeze_trunk and (args.unfrz_fast == 1 or (args.unfrz_fast < 0 and args.fast_all)))
    if _use_uf:
        from memarch_jax import fast_flags as _ff
        args.trunk_env = max(1, args.trunk_env)
        args.opt_nki = 2
        args.tail_opt = _orig_tail_opt or "v6"
        for k in _ff.FISH_FLAGS:
            setattr(args, k, True)
    args._unfrz_final_on = _use_uf
    use_fast_option = getattr(args, "fish_save_ye", False) or getattr(args, "fish_local_norm", False) or getattr(args, "fish_ddn_x3", False) or getattr(args, "fish_ddn_x2", False) or getattr(args, "fish_ddn_x1", False) or getattr(args, "fish_ddn_f8lo", False)
    if use_fast_option and not getattr(args, "fish_fast_bwd", False):
        ap.error("--fish_save_ye та --fish_local_norm потребують --fish_fast_bwd")
    return args


_NOFAST_ARGS = None


def nonfinite_leaves(tree):
    """Назви листків дерева, де є NaN/inf (хост; у реплікованого масиву — шард першого ядра, у шардованого — усі)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    bad = []
    for path, a in jax.tree_util.tree_flatten_with_path(tree)[0]:
        if a is None or not hasattr(a, "dtype") or not jnp.issubdtype(a.dtype, jnp.floating):
            continue
        shs = getattr(a, "addressable_shards", None)
        parts = [np.asarray(a)] if shs is None else [np.asarray(x.data) for x in (shs[:1] if a.sharding.is_fully_replicated else shs)]
        n = sum(int((~np.isfinite(x.astype(np.float32))).sum()) for x in parts)
        if n:
            bad.append([jax.tree_util.keystr(path), n])
    return bad


def main():
    a = parse()
    # прапорці стовбура/оптимізатора — у os.environ ДО імпорту моделі (rope_v4 читає частину під час імпорту)
    from memarch_jax import fast_flags
    fast_env = fast_flags.apply_env(fast_flags.build_env(
        a.trunk_env, a.opt_nki, a.fast_env, unfrz_final=bool(getattr(a, "_unfrz_final_on", False)),
    ))
    if a.tail_opt in ("v5", "v6"):
        from trn import bench2 as _b2
        for _k, _v in (_b2.TAIL_ENV_V6 if a.tail_opt == "v6" else _b2.TAIL_ENV_V5).items():
            os.environ[_k] = _v        # статичні NKI-ядра хвоста v5 — до першого трасування ядер
        if a.tail_opt == "v6":
            os.environ.setdefault("TAIL_DIAG", "0" if getattr(a, "_unfrz_final_on", False) else "1")
    if a.tail_opt == "v4":
        os.environ["TNS"] = "3"        # статичні NKI-ядра хвоста (tail_nki_static, v3-рівень) — до першого трасування ядер
    # 03.12 (рішення Стефана): RHC=1 більше НЕ вмикається за замовчуванням — голова 131K розморожується повністю
    # (для trn2 без OOM використовується TNF8=1 + RHEAD=1 з NKI nki_ce_onepass_tg_f8_save + nki_rare_ce_dw_f8).
    NF = bool(a.perf_diag and a.perf_nofast and _NOFAST_ARGS is not None)
    if NF:
        fast_flags.install_thread_env()          # обидва набори прапорців у потоках одного процесу
    t_proc0 = time.perf_counter()
    logf = open(a.log, "a", encoding="utf-8") if a.log else None

    def emit(**kw):
        kw["t"] = round(time.time(), 2)
        line = json.dumps(kw, ensure_ascii=False, default=float)
        print(line, flush=True)
        if logf:
            logf.write(line + "\n")
            logf.flush()
            os.fsync(logf.fileno())

    backend = "cpu"
    try:
        import jax_neuronx  # noqa: F401
        backend = "neuron"
    except Exception:  # noqa: BLE001
        pass
    if backend == "cpu":
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={a.mesh}"
    import numpy as np
    import ml_dtypes
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from memarch_jax import model, data, fishki, instinct, train_tpu
    from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, bench2, hostprep, ckpt_trn as ck, guards
    from trn import coll_check, chip_check
    t_start = time.time()
    os.makedirs(a.work, exist_ok=True)
    emit(ev="env", backend=backend, jax=jax.__version__, n_devices=len(jax.devices()), args=vars(a),
         neuron_cc_flags=os.environ.get("NEURON_CC_FLAGS", ""), fast_env=fast_flags.active_env())

    # ---- пакет старту
    init_dir = a.init
    if ck._is_s3(a.init):
        init_dir = os.path.join(a.work, "init")
        if not os.path.exists(os.path.join(init_dir, "meta.json")):
            t0 = time.perf_counter()
            ck._run("s3", "cp", "--recursive", a.init.rstrip("/") + "/", init_dir + "/", "--only-show-errors")
            emit(ev="init_fetch", s=round(time.perf_counter() - t0, 1))
    items, imeta = ck.read_local(init_dir)
    margs = types.SimpleNamespace(**vars(train_tpu._args([])))
    for k, v in imeta["args"].items():
        setattr(margs, k, v)                      # аргументи головного прогону дослівно
    if a.mix_file:
        with open(a.mix_file if os.path.isabs(a.mix_file) else
                  os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), a.mix_file)) as f:
            a.mix = f.read()
    weights = json.loads(a.mix) if a.mix else dict(imeta.get("mix") or train_tpu.MIX)
    eos = int(margs.eos) if margs.eos is not None else train_tpu.EOS_DEFAULT

    # ---- конфігурація (той самий набір, що міряв bench2; EOS справжніх даних)
    def make_extra(a):
        extra = dict(rope_read="v4", **main5.cfg_extra())
        extra.update(bench2.VARIANTS[a.variant])
        if a.tail_opt:
            extra.update({"v2": bench2.TAIL_OPTS_V2, "v3": bench2.TAIL_OPTS_V3, "v4": bench2.TAIL_OPTS_V4, "v5": bench2.TAIL_OPTS_V5,
                          "v6": bench2.TAIL_OPTS_V6}[a.tail_opt])
        if a.tail_ce_rare:
            extra["tail_ce_rare"] = a.tail_ce_rare
        extra["rope_doc_eos"] = eos
        if a.size == "small":
            extra.update(V=131328, short_v=512)
        assert not (extra.get("fish_bwd_bf16") or extra.get("fish_yb_bf16")), "лише повна точність (bf16-прапорці фішок — ні)"
        extra.update(fish_out_cap=float(a.fish_out_cap), fish_out_cap_p=float(a.fish_out_cap_p),
                     fish_out_cap_ref=str(a.fish_out_cap_ref), fish_out_cap_beta=float(a.fish_out_cap_beta),
                     mix_ctx=bool(a.mix_ctx), ptr_copy=bool(a.ptr_copy), ptr_gate_learn=bool(a.ptr_gate_learn), ptr_gate_lr_mul=float(a.ptr_gate_lr_mul), row_loop=bool(a.B > 1 if a.row_loop < 0 else a.row_loop))
        if a.trunk_attn_r == 4 and extra.get("trunk_attn") == "trunk_fast":
            extra["trunk_attn"] = "trunk_fast_r4"
        if a.fish_bal_lr > 0:
            extra.update(fish_bal_lr=float(a.fish_bal_lr), fish_bal_syn=bool(a.fish_bal_syn))
        if a.fish_refill > 0:
            extra["fish_refill"] = int(a.fish_refill)
        if getattr(a, "unfreeze_trunk", 0):
            extra.update(trunk_train=True, trunk_fish_boost=float(a.trunk_fish_boost), trunk_lr_mul=float(a.trunk_lr_mul))
        if a.fish_no_remat:
            extra["fish_remat"] = False
        if a.fish_fast_cumsum:
            extra["fish_fast_cumsum"] = True
        fish_optimizations = {k: True for k in ("fish_fast_bwd", "fish_save_ye", "fish_local_norm", "fish_reuse_gnorm", "fish_ddn_x3", "fish_ddn_x2", "fish_ddn_x1", "fish_ddn_f8lo", "fish_nki_dup", "fish_route_hw", "fish_pipe_a2a", "fish_dnorm_dup", "fish_xe_word", "fish_in_split", "fish_y_bf16w")
                              if getattr(a, k, False)}
        extra.update(fish_optimizations)
        return extra, fish_optimizations
    extra, fish_optimizations = make_extra(a)
    cfg = bt.make_cfg(a.size, a.B, 0, 1, a.E, 0, a.topk, a.cap, "bf16" if a.size == "full" else "f32", "block", extra)
    W = a.mesh
    mesh = ms.make_mesh(jax.devices()[:W])
    S, R = P(ms.AX), P()
    T, V, d, HF, E = cfg.T, cfg.V, cfg.d, cfg.fish_hf, a.E
    toks = W * cfg.B * T
    cnt = np.load(os.path.join(init_dir, "counts.npy")).astype(np.int64)[:V]
    cnt = np.pad(cnt, (0, V - len(cnt)))
    lt = np.load(os.path.join(init_dir, "lock_trust.npy")).astype(np.float32)
    consts = model.build_consts(cfg, cnt, lt)
    icfg = main5.icfg(cfg.dtype, lr=a.lr or main5.LR)
    if a.opt_lr_mul:
        icfg = dataclasses.replace(icfg, lr_mul=tuple((x.split(":")[0], float(x.split(":")[1]))
                                                       for x in a.opt_lr_mul.split(",") if x))
    if a.opt_gear_cap:
        icfg = dataclasses.replace(icfg, gear_cap=tuple((x.split(":")[0], float(x.split(":")[1]))
                                                         for x in a.opt_gear_cap.split(",") if x))
    emit(ev="config", variant=a.variant, split=a.split, T=T, V=V, d=d, E=E, topk=a.topk, eos=eos, tokens_per_step=toks,
         instinct={k: getattr(icfg, k) for k in ("lr_peak", "scale", "snr", "snr_only", "gearbox", "damp",
                                                 "card_by_kind", "cards", "lr_mul", "gear_cap", "culprit", "g_max")},
         model={k: getattr(cfg, k) for k in ("inst_word", "iw_rewrite", "remind", "remind_cand", "remind_mask_main",
                                             "remind_blank", "remind_w", "fish_center", "fish_center_skip_eos",
                                             "attn_gain", "prev_in", "rope_pcut", "rope_anchor_top", "frac",
                                             "attn_impl", "attn_pv", "rope_pv", "rope_doc_eos", "rope_read",
                                             "trunk_attn", "tail_attn_impl", "B", "row_loop", "fish_remat",
                                             "fish_fast_cumsum", "fish_out_cap", "fish_out_cap_p", "fish_out_cap_ref",
                                             "mix_ctx", "fish_refill", "fish_bal_lr", "fish_bal_syn", "tail_ce_onepass", "tail_ce_nki", "tail_ce_rare", "tail_ce_wt", "tail_ce_nr", "tail_qkv_bwd_bf16", "tail_lin_bf16",
                                             "tail_qkv_bwd_pack")} | fish_optimizations,
         lr_sched={"steps": a.lr_steps or main5.STEPS, "cooldown_from": int(0.8 * (a.lr_steps or main5.STEPS))},
         main5_args_from=imeta.get("src"), synth=a.synth, fish_bos_frac=a.fish_bos_frac, rollback=a.rollback)

    # ---- стан: стовбур з пакета, фішки нові (down = 0)
    np_dt = ml_dtypes.bfloat16 if cfg.dtype == "bf16" else np.float32
    rest_items = [(p[1:], arr) for p, arr in items if p[0] == "params"]
    rest = ck.unflatten(rest_items)
    want = bt.trunk_shapes(cfg, lt)
    got_sh = jax.tree_util.tree_map(lambda x: (tuple(x.shape)), rest)
    want_sh = jax.tree_util.tree_map(lambda x: (tuple(x.shape)), want)
    assert got_sh == want_sh, f"форми стовбура з пакета не збігаються з моделлю: {got_sh} vs {want_sh}"
    rest = jax.tree_util.tree_map(lambda x, w_: np.asarray(x).astype(w_.dtype), rest, want)
    gate0 = None
    mix_w_orig = np.asarray(rest["mix_w"])                  # стала g чекпойнта (для mixctx_gain у eval)
    if a.mix_ctx and a.mix_ctx_init:
        # copy_diag 18.11: G1 = (mix_w, u) підібрані разом на кеші справжнього стовбура (fit_gate.py, val NLL на замках
        # 3.2276 → 3.1263); mix_w — заморожена вага стовбура, береться з G1 (з нею навчено u); u — старт mix_u
        gz = np.load(a.mix_ctx_init if os.path.isabs(a.mix_ctx_init)
                     else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), a.mix_ctx_init))
        assert gz["G1_mw"].shape == rest["mix_w"].shape and gz["G1_u"].shape == (d,), (gz["G1_mw"].shape, gz["G1_u"].shape)
        rest["mix_w"] = gz["G1_mw"].astype(rest["mix_w"].dtype)
        gate0 = gz["G1_u"].astype(np.float32)
    rest = ms.put(rest, mesh, R)
    mix_w_orig = ms.put(mix_w_orig, mesh, R)
    tau0 = [arr for p, arr in items if p[0] == "tau"][0].astype(np.float32)
    i_init = int(imeta["step"])

    def fresh_fish(seed):
        """128 фішок MoE: up ~ N(0, 1/d) (як fishki.init), down = 0 (нульовий внесок), norm = 1; роутер N(0, 0.02²)."""
        def local(key):
            c = lax.axis_index(ms.AX)
            k = jax.random.fold_in(key, c)
            up = (jax.random.normal(k, (E // W, d, HF), jnp.float32) * d ** -0.5).astype(cfg.cdt)
            return {"down": jnp.zeros((E // W, HF, d), cfg.cdt), "norm": jnp.ones((E // W, d), cfg.cdt), "up": up}
        f = jax.jit(ms.smap(local, mesh, (R,), S))
        lay = f(jax.random.PRNGKey(seed))
        rng = np.random.default_rng(seed + 1)
        rt = ms.put((rng.standard_normal((d, E)) * 0.02).astype(np_dt), mesh, R)
        return [lay], [rt]

    # ---- дані: корпус видів (картка Instinct = вид кроку), held-out, нагадування — як train_tpu з аргументами main5
    fish_kinds = {k: {s: weights[s] for s in srcs if s in weights} for k, srcs in train_tpu.FISH_KINDS.items()}
    fish_kinds = {k: v for k, v in fish_kinds.items() if v}
    assert icfg.cards == len(fish_kinds) + 1, (icfg.cards, fish_kinds)
    cache = os.path.join(a.work, "corpus_cache")
    eval_cache = cache + "_eval"
    ho = train_tpu.Heldout(data, margs.heldout_tok, eval_cache)
    ho.eos = eos
    if a.old_shards:                       # 19.11: список шматків старого чекпойнта (виключити прочитане, eval як був)
        with open(a.old_shards if os.path.isabs(a.old_shards) else
                  os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), a.old_shards)) as f:
            data.OLD_SHARDS.update(json.load(f))
    data.REFRESH_S = float(a.data_refresh_s)
    data.NO_REREAD = bool(a.no_reread)
    data.SYNTH_NO_READ = bool(a.no_reread)          # синтетичні кроки не витрачають корпус (див. data.SYNTH_NO_READ)
    # 24.11: held-out шматок нових джерел = останній у списку НА СТАРТІ; корпус дописується → після рестарту «останній»
    # інший (і вже, можливо, прочитаний тренуванням). Беремо список з мета найновішого чекпойнта, якщо він там є.
    prev_last = {}
    if a.resume:
        try:
            _st = ck.Store(a.store, a.shm)
            _h = _st.steps()
            if _h:
                _mp = os.path.join(a.shm, "_meta_peek.json")
                if ck._is_s3(a.store):
                    ck._run("s3", "cp", _st._p(f"step_{_h[-1]}", "meta.json"), _mp, "--only-show-errors")
                else:
                    import shutil as _sh
                    _sh.copyfile(_st._p(f"step_{_h[-1]}", "meta.json"), _mp)
                with open(_mp, encoding="utf-8") as f:
                    prev_last = dict(json.load(f).get("heldout_last") or {})
        except Exception as e:  # noqa: BLE001
            emit(ev="heldout_peek_err", err=f"{type(e).__name__}: {e}"[:300])
    if a.ls_cache_s > 0:
        t_ls = time.perf_counter()
        data.LS_TTL = float(a.ls_cache_s)
        data.prefill_ls(a.data_root, [s for s in weights if s not in data.OLD_SHARDS] + list(weights), threads=16)
        emit(ev="startup", stage="ls_prefill", s=round(time.perf_counter() - t_ls, 1), n=len(weights))
    for s in weights:
        ho.last[s] = prev_last.get(s) or (sorted(data.OLD_SHARDS[s])[-1] if s in data.OLD_SHARDS
                                          else data._ls(a.data_root, s)[-1])
    emit(ev="heldout", last=dict(ho.last), from_ckpt=sorted(prev_last))
    if a.ls_cache_s > 0 and ck._is_s3(a.data_root):
        t_f = time.perf_counter()
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(16) as ex_:
            list(ex_.map(lambda s_: data._fetch(a.data_root, s_, ho.last[s_], eval_cache), list(weights)))
        emit(ev="startup", stage="eval_fetch", s=round(time.perf_counter() - t_f, 1))
    t_dc = time.perf_counter()
    corpus = data.KindCorpus(fish_kinds, fishki.pools(cfg), cfg.fish_c, root=a.data_root, seq=T, seed=margs.seed,
                             rank=0, world=1, cache=cache, eos=eos, bos_frac=a.fish_bos_frac)
    pf_ind = lambda x: hostprep.induct_parallel(x, V, consts["lock_bucket"], threads=a.prep_threads)
    rem_x = build_reminders(margs, cfg, W, data)
    if a.synth == "off":
        rem_x.synth, rem_x.mix_fracs = 0, None
    elif a.synth == "full":
        rem_x.short = False                     # data.Reminders: щільні епізоди в рядках повної довжини
    prep_fn = lambda x: dict(pf_ind(x), rem=np.zeros(x.shape, np.int8), rem_y=np.zeros(x.shape, np.int32))
    # 08.12: місткість обміну emb (REC_CAP) тримає завантажувач — синтетика й будь-який текст (data.EmbFit)
    emb_fit = None
    if os.environ.get("REC", "0") == "1" and cfg.B == 1:
        emb_fit = data.EmbFit(consts["sc"]["sv_ids"], V, W, int(os.environ.get("REC_CAP", "256")),
                              stripe=os.environ.get("REMB", "0") == "1",
                              needle=None if rem_x is None else (rem_x.k0, rem_x.mark))
    hl = data.HostLoader(corpus, W * cfg.B, prep_fn=pf_ind, depth=3, xform=rem_x, fit=emb_fit)

    def first128(x):
        idx = np.where(x == eos, np.arange(x.shape[1])[None, :], -1)
        last = np.maximum.accumulate(idx, axis=1)
        return ((last >= 0) & (np.arange(x.shape[1])[None, :] - last < 128)).astype(np.int8)
    evals = {}
    for nm, w in train_tpu.EVAL_SETS.items():
        w = {k: v for k, v in (w or weights).items() if k in weights}
        if not w:
            continue
        ec = data.Corpus(w, root=a.data_root, seq=T, seed=10_000 + margs.seed, rank=0, world=1, cache=eval_cache, eos=eos)
        ec.fit = emb_fit                        # eval іде через той самий обмін emb, а перевірки місткості там не було
        for src in ec.sources:
            src.names = [ho.last[src.src]]
            src.frozen = True
            src._order()
        evals[nm] = []
        for _ in range(a.eval_batches):
            xy = ec.batch(W * cfg.B)
            pr = dict(prep_fn(xy[:, :-1]), first128=first128(xy[:, :-1]))
            evals[nm].append((ms.put(xy.astype(np.int32), mesh, S), ms.put(pr, mesh, S)))
    if a.eval_eos:
        # r3 / train_tpu --eval_eos: рядки суміші, що починаються з EOS (початок документа) — набір, де фішки шкодили
        ec = data.Corpus({k: v for k, v in weights.items()}, root=a.data_root, seq=T, seed=20_000 + margs.seed, rank=0,
                         world=1, cache=eval_cache, eos=eos)
        ec.bos_frac = 1.0
        ec.fit = emb_fit
        for src in ec.sources:
            src.names = [ho.last[src.src]]
            src.frozen = True
            src._order()
        evals["eos"] = []
        for _ in range(a.eval_batches):
            xy = ec.batch(W * cfg.B)
            pr = dict(prep_fn(xy[:, :-1]), first128=first128(xy[:, :-1]))
            evals["eos"].append((ms.put(xy.astype(np.int32), mesh, S), ms.put(pr, mesh, S)))
        emit(ev="eval_eos", rows=int(xy.shape[0]), rows_from_eos=int((xy[:, 0] == eos).sum()))
    if a.perf_diag:
        emit(ev="startup", stage="data", s=round(time.perf_counter() - t_dc, 1), since_proc=round(time.perf_counter() - t_proc0, 1))
    emit(ev="data", sources=len(weights), kinds=list(fish_kinds), eos=eos, root=a.data_root,
         eval_sets={k: len(v) for k, v in evals.items()}, synth=a.synth, remind_level=rem_x.plevel_at(i_init) if rem_x.pack else None)

    # ---- кроки (текст і синтетика — спільні фішки, Instinct, стовбур; інший лише хвіст)
    step = ms2.make_train_step2(cfg, consts, mesh, icfg, rollback=bool(a.rollback))
    cfg_syn = dataclasses.replace(cfg, remind_only=True,
                                  remind_w=(margs.remind_w_synth if margs.remind_w_synth >= 0 else cfg.remind_w),
                                  remind_mean=bool(margs.remind_pack), remind_strict=False)
    step_syn = ms2.make_train_step2(cfg_syn, consts, mesh, icfg, share=step, share_trunk=True, rb=step.rb)
    env_nf = step_nf = step_syn_nf = None
    if NF:
        an = _NOFAST_ARGS
        env_nf = fast_flags.build_env(an.trunk_env, an.opt_nki, an.fast_env)
        with fast_flags.thread_env(env_nf):
            extra_nf, _ = make_extra(an)
            cfg_nf = bt.make_cfg(a.size, a.B, 0, 1, a.E, 0, a.topk, a.cap, "bf16" if a.size == "full" else "f32", "block", extra_nf)
            consts_nf = model.build_consts(cfg_nf, cnt, lt)
            step_nf = ms2.make_train_step2(cfg_nf, consts_nf, mesh, icfg, rollback=bool(a.rollback))
            cfg_syn_nf = dataclasses.replace(cfg_nf, remind_only=True, remind_w=cfg_syn.remind_w,
                                             remind_mean=cfg_syn.remind_mean, remind_strict=False)
            step_syn_nf = ms2.make_train_step2(cfg_syn_nf, consts_nf, mesh, icfg, share=step_nf, share_trunk=True, rb=step_nf.rb)
        emit(ev="perf_nofast_cfg", env=env_nf, diff={k: (getattr(cfg, k), getattr(cfg_nf, k)) for k in cfg.__dataclass_fields__
                                                     if getattr(cfg, k) != getattr(cfg_nf, k)})
    blk = step.block

    # ---- відновлення або старт
    store = ck.Store(a.store, a.shm)
    saver = ck.Saver(store, keep=a.ckpt_keep, emit=emit)
    have = store.steps() if a.resume else []
    fish_start = i_init
    rb = step.rb
    if have:
        s_ = have[-1]
        t0 = time.perf_counter()
        loc = os.path.join(a.shm, f"restore_{s_}")
        store.get_dir(s_, loc)
        t1 = time.perf_counter()
        ritems, rmeta = ck.read_local(loc)
        tree = ck.unflatten(ritems)
        layers = [ms.put(l, mesh, S) for l in tree["layers"]]
        routers = [ms.put(r_, mesh, R) for r_ in tree["routers"]]
        ost = {"small": ms.put(tree["opt"]["small"], mesh, R),
               "fish": [tuple(ms.put(x, mesh, S) for x in fm) for fm in tree["opt"]["fish"]],
               "router": [tuple(ms.put(x, mesh, R) for x in rm) for rm in tree["opt"]["router"]]}
        tau = ms.put(tree["tau"].astype(np.float32), mesh, R)
        if "rest" in tree:                      # чекпойнт після розморожування: стовбур уже свій (не з пакета старту)
            rest = ms.put(jax.tree_util.tree_map(lambda x, w_: np.asarray(x).astype(np.asarray(w_).dtype), tree["rest"],
                                                 jax.device_get(rest)), mesh, R)
        if "trunk" in tree["opt"]:
            # 06.12 (hunt1): на хості (numpy) — TrunkOpt.put_ms сам кладе великі m шардованими (RSH) і смугує emb;
            # раніше спершу ВСІ m реплікувались на кожне ядро (~1.9 ГБ/ядро зайвого HBM до першого кроку)
            ost["trunk"] = {k_: jax.tree_util.tree_map(np.asarray, tree["opt"]["trunk"][k_]) for k_ in ("m", "cs")
                            if k_ in tree["opt"]["trunk"]}
            ost["trunk"].setdefault("cs", {})
        if blk.mix_on:
            mx = list(tree["opt"]["mixu"])
            mx = mx + [{}] * (2 - len(mx))                       # порожній cs не пишеться в чекпойнт
            u_np = np.asarray(tree["mix_u"])
            if blk.ptr_nw and u_np.shape[0] == cfg.d:
                # --ptr_gate_learn з чекпойнта без хвоста: дописуємо 7 логітів (старт = mix_w[0]) і нулі в стан Instinct
                _pad = lambda x: (np.concatenate([np.asarray(x), np.zeros((blk.ptr_nw,) + np.asarray(x).shape[1:], np.asarray(x).dtype)])
                                  if (hasattr(x, "shape") and np.ndim(x) >= 1 and np.shape(x)[0] == cfg.d) else x)
                mx = [jax.tree_util.tree_map(_pad, x) for x in mx]
            ost["mixu"] = tuple(ms.put(x, mesh, R) for x in mx)
            mix_u = blk.ext_mix_u(u_np.astype(np_dt), np.asarray(tree["mix_w"]))
            if "rest" not in tree:
                rest = dict(rest, mix_w=ms.put(np.asarray(tree["mix_w"]).astype(np_dt), mesh, R))
        else:
            mix_u = blk.zeros_mix_u()
        capr = [ms.put(np.asarray(c_, np.float32).reshape(1), mesh, R) for c_ in tree["capr"]] if "capr" in tree \
            else blk.zeros_capr()
        i = int(rmeta["step"])
        fish_start = int(rmeta.get("fish_start", i_init))
        hl.load_state_dict(rmeta["data_state"])
        if rmeta.get("remind") is not None:
            rem_x.load(rmeta["remind"])
        if rb is not None and rmeta.get("rollback"):
            rb.lema = np.asarray(rmeta["rollback"]["lema"], np.float64)
            rb.cool = np.asarray(rmeta["rollback"]["cool"], bool)
            rb.n_hits = int(rmeta["rollback"]["n_hits"])
        import shutil
        shutil.rmtree(loc, ignore_errors=True)
        emit(ev="resume", step=i, from_store=a.store, download_s=round(t1 - t0, 1),
             load_s=round(time.perf_counter() - t1, 1), fish_start=fish_start, rollback_hits=getattr(rb, "n_hits", None),
             capr=[float(np.asarray(c_)[0]) for c_ in capr], mix_u_norm=float(np.linalg.norm(np.asarray(mix_u, np.float64))))
    else:
        layers, routers = fresh_fish(a.seed)
        mix_u = blk.ext_mix_u(np.zeros((cfg.d,), np_dt) if gate0 is None else gate0.astype(np_dt), np.asarray(rest["mix_w"]))
        capr = blk.zeros_capr()
        ost = step.init_opt(layers, routers, mix_u if blk.mix_on else None)
        tau = ms.put(tau0, mesh, R)
        i = i_init
        ds = imeta.get("data_state")
        if ds and "subs" in ds:
            hl.load_state_dict(ds)
        elif ds and "_n" in ds:                                 # лише номер батчу (тест на ПК)
            hl.load_state_dict(dict(hl.c.state_dict(), _n=int(ds["_n"])))
        if rem_x is not None and isinstance(ds, dict) and "_remind" in ds:
            rem_x.load(ds["_remind"])
        emit(ev="fresh", step=i, note="стовбур з пакета старту, фішки нові (down=0), дані з позиції чекпойнта")
    state = {"rest": rest, "layers": layers, "routers": routers, "tau": tau, "step": i, "opt": ost, "capr": capr,
             "mix_u": mix_u}
    # ---- 25.11: зміщення вибору фішок (--fish_bal_lr), облік експозиції, EMA
    from trn import fish_load as fload, fishsplit as fsp_
    if blk.bal:
        fb_rows = blk.zeros_fbias()
        src_fb = "zeros"
        if have and "fbias" in tree:
            try:
                got = [[np.asarray(r_, np.float32).reshape(-1) for r_ in lay_] for lay_ in tree["fbias"]]
                if len(got) == blk.M and all(len(g_) >= 1 and all(r_.shape == (E,) for r_ in g_) for g_ in got):
                    fb_rows = [[ms.put(g_[min(j_, len(g_) - 1)], mesh, R) for j_ in range(blk.bal_rows)] for g_ in got]
                    src_fb = "ckpt"
            except Exception as e:  # noqa: BLE001
                emit(ev="fish_bal_load_err", err=f"{type(e).__name__}: {e}"[:300])
        state["fbias"] = fb_rows
        emit(ev="fish_bal", lr=float(a.fish_bal_lr), rows=blk.bal_rows, src=src_fb,
             bias_absmax=[float(np.max(np.abs(np.asarray(r_)))) for lay_ in fb_rows for r_ in lay_])
    flog = None
    if a.fish_load_log:
        flog = fload.FishLoadLog(blk.M, E, icfg.cards, cfg.B * T, int(cfg.fish_topk),
                                 fsp_.cap_of(cfg, cfg.B * T, E), W, a.fish_starve_thr)
        if have and rmeta.get("fish_load"):
            emit(ev="fish_load_resume", ok=flog.load_state_dict(rmeta["fish_load"]))
    fema = None
    if a.fish_ema > 0:
        fema = fload.FishEMA(mesh, a.fish_ema, a.fish_ema_every, a.fish_ema_dtype)
        ok_e = False
        if have and "ema" in tree:
            ok_e = fema.load(tree["ema"], rmeta.get("fish_ema"), lambda t_: ms.put(t_, mesh, S), lambda t_: ms.put(t_, mesh, R),
                             state["layers"], state["routers"])
        if not ok_e:
            fema.init(state["layers"], state["routers"])
        emit(ev="fish_ema", beta=fema.beta, every=fema.every, a=fema.a, dtype=fema.dtype_name, src="ckpt" if ok_e else "weights",
             n_upd=fema.n_upd, mem_gb_core=round(sum(int(np.prod(v.shape)) * (2 if a.fish_ema_dtype == "bf16" else 4)
                                                     for l_ in state["layers"] for v in l_.values()) / W / 1e9, 3))
    # п.18 (bug_hunt_2411): стан Instinct стовбура для розморожування — на хості, у чекпойнти; без прапорця його немає
    if have and "trunk_opt" in tree:
        state["trunk_opt"] = jax.tree_util.tree_map(np.asarray, tree["trunk_opt"])
        state["trunk_opt"].setdefault("cs", {})
        emit(ev="trunk_opt", src="resume", n_m=len(state["trunk_opt"]["m"]))
    elif a.trunk_opt_init:
        from trn import trunk_opt as tro
        src_ = a.trunk_opt_init
        if ck._is_s3(src_):
            src_ = os.path.join(a.work, "trunk_opt_init")
            ck._run("s3", "cp", "--recursive", a.trunk_opt_init.rstrip("/") + "/", src_ + "/", "--only-show-errors")
        state["trunk_opt"], tmeta = tro.load_package(src_, jax.device_get(rest))
        emit(ev="trunk_opt", src=a.trunk_opt_init, n_m=len(state["trunk_opt"]["m"]),
             report=(tmeta or {}).get("report", {}).get("why"))
    if have and "stefan_past" in tree and getattr(blk, "stefan_mode", 0) > 0:
        # 06.12 (hunt2): минуле SBH з чекпойнта (див. save) — живі кроки після resume йдуть з тими самими метриками межі
        blk._stefan_box["past"] = ms.put(tree["stefan_past"], mesh, R)
        blk._stefan_box["pending"] = None
        blk._stefan_box["step"] = int(rmeta.get("stefan_step", 0))
        emit(ev="stefan_past", src="resume", step=blk._stefan_box["step"])
    if getattr(a, "unfreeze_trunk", 0):
        # 25.11 розморожування: якщо стану стовбура в оптимізаторі ще немає (перший запуск з прапорцем) —
        # теплий стан (чекпойнт до розморожування / --trunk_opt_init) або нуль → сухі кроки → передача
        if "trunk" not in state["opt"]:
            tro_ = step.opt.trunk_opt(state["rest"])
            small_h = {k_: np.asarray(v_) for k_, v_ in jax.device_get(state["opt"]["small"]).items()}
            ts_ = state.pop("trunk_opt", None)
            src_t = "warm" if ts_ is not None else "zero"
            if ts_ is None:
                ts_ = tro_.state_zero(jax.device_get(state["rest"]), small_h)
            dry_meta = (rmeta.get("trunk_dry_left") if have else None)
            nd = int(dry_meta) if dry_meta is not None else int(a.trunk_dry)
            state["opt"] = step.opt.unfreeze_state(state["rest"], state["opt"], ts_, dry_steps=nd, gear=int(a.unfreeze_gear))
            emit(ev="unfreeze_trunk", src=src_t, dry=nd, gear=int(a.unfreeze_gear), boost=float(a.trunk_fish_boost),
                 lr_mul=float(a.trunk_lr_mul),
                 n_tensors=tro_.n, P0=step.opt.P0)
        else:
            state.pop("trunk_opt", None)
            emit(ev="unfreeze_trunk", src="resume", P=int(np.shape(state["opt"]["small"]["gain"])[-1]))
    if blk.mix_on:
        emit(ev="mix_ctx", init=a.mix_ctx_init or "u=0", mix_u_norm=float(np.linalg.norm(np.asarray(mix_u, np.float64))),
             mix_w=np.asarray(state["rest"]["mix_w"], np.float32).round(3).tolist())

    # ---- батчі на ядра у фоні (разом зі станом даних ПІСЛЯ цього батчу — для чекпойнта)
    dq = queue.Queue(2)
    stop_ev = threading.Event()

    def feeder():
        try:
            while not stop_ev.is_set():
                xy, prep = hl.next()
                if os.environ.get("TNH", "0") == "1":       # індекси рідкісних CE хвоста з хоста (TAIL_ENV_V6)
                    prep = ms2.add_host_ce_idx(np.asarray(xy), prep, cfg, consts)
                if os.environ.get("REC", "0") == "1" and getattr(blk, "emb_cap", 0):
                    try:
                        ms2.check_emb_cap(np.asarray(xy), cfg, consts, blk.emb_cap, mesh.devices.size,
                                          stripe=bool(getattr(blk, "emb_stripe", False)))
                    except RuntimeError as e_cap:       # 08.12: за побудовою неможливо (EmbFit); ран не зупиняємо — гучна подія
                        emit(ev="guard", kind="emb_cap", reason=str(e_cap), n=int(hl.state_dict().get("_n", 0)) - 1, mode="observe")
                rare_, big_ = ms2.rare_plan(np.asarray(xy), prep, cfg, consts, blk.rare_big)
                st_ = hl.state_dict()
                n_b = int(st_.get("_n", 0)) - 1
                syn = bool(rem_x is not None and rem_x.synth_at(n_b))
                kind = int(np.asarray(prep["kind"]).reshape(-1)[0]) if "kind" in prep else 0
                cmp_ = bool(compact_on and not syn and ms2.compact_tail_ce_eligible(np.asarray(xy), prep, cfg, consts))
                b = {"xy": ms.put(np.asarray(xy, np.int32), mesh, S), "prep": ms.put(prep, mesh, S),
                     "compact_tail_ce": cmp_,
                     "card": (icfg.cards - 1) if syn else kind, "_syn": syn, "_n": n_b,
                     "_rare": rare_, **({"ce_big": ms.put(big_, mesh, S)} if big_ is not None and not syn else {}),
                     "_rows": int(np.asarray(prep["rem"]).any(1).sum()) if "rem" in prep else 0}
                while not stop_ev.is_set():
                    try:
                        dq.put((b, st_, rem_x.state() if rem_x is not None else None), timeout=0.2)
                        break
                    except queue.Full:
                        pass
        except BaseException as e:  # noqa: BLE001
            dq.put((e, None, None))
    compact_on = step.block.tail_compact is not None          # tail_ce_skip_padding (агент хвоста, 18.11)
    th = threading.Thread(target=feeder, daemon=True)
    th.start()

    wait_t = [0.0]

    def data_wait_event(extra=None):
        """Хто чекає на сховище — у журнал не частіше, ніж раз на data.WAIT_LOG_S."""
        w_ = dict(data.WAITS)
        if (w_ or hl.starved_since is not None) and time.time() - wait_t[0] >= data.WAIT_LOG_S:
            wait_t[0] = time.time()
            emit(ev="data_wait", shards=len(w_), starved=hl.starved_since is not None, **(extra or {}),
                 waiting=[dict(shard=k_, s=round(time.time() - v_["since"]), tries=v_["tries"], err=v_["err"][-160:])
                          for k_, v_ in sorted(w_.items())[:8]])

    def get_batch(on_idle=None):
        """Наступний батч. Поки його немає, раз на 2 с — on_idle() (сторожі, spot, чекпойнт); True від нього → None."""
        while True:
            try:
                b, st_, rs_ = dq.get(timeout=2.0)
                break
            except queue.Empty:
                data_wait_event()
                if on_idle is not None and on_idle():
                    return None
                if on_idle is None and starved_s() > a.data_wait_max_min * 60:
                    raise RuntimeError(f"сховище даних недоступне {starved_s() / 60:.0f} хв")
        if isinstance(b, BaseException):
            raise b
        return b, st_, rs_

    def starved_s():
        t_ = hl.starved_since
        return 0.0 if t_ is None else time.time() - t_

    def lr_of(i_):
        lr = main5.lr_at(i_, steps=a.lr_steps or main5.STEPS, lr=icfg.lr_peak)
        if a.fish_warmup > 0:
            lr *= min(1.0, (i_ - fish_start + 1) / a.fish_warmup)
        return np.float32(lr)

    # ---- перша компіляція всіх блоків одночасно
    # 29.11: старт trn_1129_1501 мовчки стояв 37 хв тут — стек усіх потоків кожні 5 хв до кінця першої компіляції
    import faulthandler
    # 05.12: періодичний дамп чужих потоків (dump_traceback_later, repeat) читає кадри потоків, що працюють, без GIL —
    # 5 стартів падали з rc 139 саме на 2–3-му дампі (кожні 300 с від цього місця). Вимкнено; лишився лише дамп на фатальний сигнал.
    if os.environ.get("WARM_DUMP_EVERY"):
        faulthandler.dump_traceback_later(int(os.environ["WARM_DUMP_EVERY"]), repeat=True, file=sys.stderr)
    if not faulthandler.is_enabled():      # 05.12: стек потоку, що впав, на SIGSEGV/SIGABRT (trn_1204_2212 упав без стека)
        faulthandler.enable(file=sys.stderr, all_threads=True)
    # 05.12: усі NKI-модулі імпортуються тут, у головному потоці, ДО паралельних jobs (лінивий імпорт з потоків
    # робив setenv під час getenv в інших потоках → GPF у glibc, rc 139 на 3 стартах)
    import importlib as _il
    for _m in ("memarch_jax.celse_nki", "memarch_jax.inst_nki", "memarch_jax.tail_nki", "memarch_jax.tail_nki_static",
               "memarch_jax.trunk_nki", "memarch_jax.stefan_nki", "memarch_jax.trunk_bwd_nki", "trn.fish_nki", "trn.nki_kernels"):
        try:
            _il.import_module(_m)
        except Exception as _e:  # noqa: BLE001
            print(f"[preimport] {_m}: {type(_e).__name__}: {_e}", flush=True)
    from trn import nki_noframe as _nkif
    emit(ev="nki_noframe", on=_nkif.install())   # NKIF=1: без цього jaxpr NKI тримають кадри з тензорами (OOM HBM 05.12)
    _tw = time.perf_counter()
    b0, st0, rs0 = get_batch()
    emit(ev="warm_stage", stage="first_batch", s=round(time.perf_counter() - _tw, 1))
    b0 = dict(b0, lr=lr_of(i))
    from trn import hbm_diag
    hbm_diag.report("state", emit, {"state": state})
    jobs = {f"txt.{k}": v for k, v in step.warm_jobs(state, b0).items()}
    emit(ev="warm_stage", stage="warm_jobs", s=round(time.perf_counter() - _tw, 1))
    bl = step.block
    h0 = ms2.put_zeros((W * cfg.B, T, d), np_dt, mesh, S)
    xy0, pr0 = b0["xy"], b0["prep"]
    _st_on = getattr(bl, "stefan_mode", 0) > 0
    rest_w = bl.shard_rest(state["rest"]) if (bl.remb or bl.rpag or bl.rhead) else state["rest"]
    rest_tail_w = dict(rest_w, final=state["rest"]["final"]) if (bl.rpag or bl.rhead) else state["rest"]
    z = lambda s_, spec=S: ms2.put_zeros(s_.shape, s_.dtype, mesh, spec)
    if _st_on:
        _sp0 = bl._stefan_box["past"] if bl._stefan_box["past"] is not None else bl.init_stefan_past()
        _esv0 = bl._get_emb_sv(rest_w) if bl.remb else None
        if bl.rtr_fast:
            _sfa_w, _sfb_w = bl._get_stefan_fwd_ab(rest_w)
            _rhf_w = bool(bl.rhead_full and not getattr(bl, "_h8_in_fish_p1", False))
            _h8_w = bl._get_head8_loc(rest_w) if _rhf_w else None
            _fa_sh_w = jax.eval_shape(
                _sfa_w, rest_w, xy0, pr0, state["tau"], _sp0,
                *((_esv0,) if bl.remb else ()), *((_h8_w[0],) if _rhf_w else ()),
            )
            _sta_w = {
                k_: (None if v_ is None else (z(v_, R) if k_ == "rope_tau_new"
                     else jax.tree_util.tree_map(lambda s_: z(s_, S), v_)))
                for k_, v_ in _fa_sh_w[0].items()
            }
            tr_sh = jax.eval_shape(_sfb_w, rest_w, xy0, pr0, state["tau"], bl._pack_st_b(_sta_w), z(_fa_sh_w[1]))
            del _sta_w
        else:
            _sf_w = bl._get_stefan_fwd(rest_w)
            tr_sh = jax.eval_shape(_sf_w, rest_w, xy0, pr0, state["tau"], _sp0, *((_esv0,) if bl.remb else ()))
    else:
        tr_sh = jax.eval_shape(bl.trunk, state["rest"], xy0, pr0, state["tau"])
    PTR = bool(getattr(bl, "ptr_on", False))
    if PTR:   # стовбур з ptr_copy віддає ще on_mix: (h, c1, g, on_mix, rtn, vec[, ring_acts])
        c10, g00, on0, rtn0 = z(tr_sh[1]), z(tr_sh[2]), z(tr_sh[3]), z(tr_sh[4], R)
        tvec_sh = tr_sh[5]
    else:
        c10, g00, rtn0 = z(tr_sh[1]), z(tr_sh[2]), z(tr_sh[3], R)
        tvec_sh = tr_sh[4]
    mu0 = state["mix_u"]
    TA = ((h0, c10, g00, on0) if PTR else (h0, c10, g00))   # хвіст з ptr_copy бере on_mix одразу після g
    jax.eval_shape(step_syn.block.tail, rest_tail_w, *TA, state["tau"], rtn0, xy0, pr0, mu0)
    step_syn.block.keys["trunk"] = bl.keys["trunk"]
    if not _st_on:
        jobs["txt.trunk_h"] = lambda: bl.trunk_h(state["rest"], xy0, pr0, state["tau"])
        jobs["txt.side"] = lambda: bl.side(state["rest"], h0, xy0, pr0)
    jobs["txt.tail_fast"] = lambda: bl.tail_fast(rest_tail_w, *TA, state["tau"], rtn0, xy0, pr0, mu0)
    if a.synth != "off":
        jobs["syn.tail"] = lambda: step_syn.block.tail(rest_tail_w, *TA, state["tau"], rtn0, xy0, pr0, mu0)
        ta_syn = jax.eval_shape(step_syn.block.tail, rest_tail_w, *TA, state["tau"], rtn0, xy0, pr0, mu0)
        capr_f0, capr_o0, _ = bl.capr_pair(state, syn=True)
        fi_sh = jax.eval_shape(bl.fish, state["layers"][0], state["routers"][0], h0, xy0, capr_f0[0])
        sc0 = ms.put(np.asarray([1e-4, 0.0], np.float32), mesh, R)
        jobs["syn.opt_prep"] = lambda: step.opt.prep(state["opt"]["small"], sc0, z(tvec_sh), z(ta_syn[1]), z(fi_sh[1]),
                                                     capr_o0)
    exy, epr = evals["mix"][0]
    if _st_on:
        _sev_w = bl._get_stefan_ev(rest_w)
        _sev_args_w = (rest_w, exy, epr, state["tau"], _sp0) + ((_esv0,) if bl.remb else ())
        jobs["ev.trunk"] = lambda: _sev_w(*_sev_args_w)
        ev_sh = jax.eval_shape(_sev_w, *_sev_args_w)
    else:
        jobs["ev.trunk"] = lambda: bl._ev_trunk(state["rest"], exy, epr, state["tau"])
        ev_sh = jax.eval_shape(bl._ev_trunk, state["rest"], exy, epr, state["tau"])
    rest_ev_w = ({k_: v_ for k_, v_ in state["rest"].items() if k_ not in ms2._TRUNK_ONLY_REST}
                 if (bl.remb or bl.rpag or bl.rhead) else state["rest"])
    jobs["ev.tail"] = lambda: bl._ev_tail(rest_ev_w, h0, z(ev_sh[1]), z(ev_sh[2]), *((z(ev_sh[3]),) if PTR else ()), state["tau"], exy, epr, mu0)
    state_nf = None
    if NF:
        with fast_flags.thread_env(env_nf):
            state_nf = dict(state, opt=step_nf.init_opt(state["layers"], state["routers"], state["mix_u"] if step_nf.block.mix_on else None))
            bn = step_nf.block
            jobs_nf = dict(step_nf.warm_jobs(state_nf, b0))
            jobs_nf["trunk_h"] = lambda: bn.trunk_h(state_nf["rest"], xy0, pr0, state_nf["tau"])
            jobs_nf["side"] = lambda: bn.side(state_nf["rest"], h0, xy0, pr0)
            jobs_nf["tail_fast"] = lambda: bn.tail_fast(state_nf["rest"], *TA, state_nf["tau"], rtn0, xy0, pr0, mu0)
            if a.synth != "off":
                jobs_nf["syn.tail"] = lambda: step_syn_nf.block.tail(state_nf["rest"], *TA, state_nf["tau"], rtn0, xy0, pr0, mu0)
        step_syn_nf.block.keys["trunk"] = bn.keys.get("trunk")

        def _in_nf(fn_):
            def _r():
                with fast_flags.thread_env(env_nf):
                    return fn_()
            return _r
        for k_, v_ in jobs_nf.items():
            jobs[f"nofast.{k_}"] = _in_nf(v_)
    t0 = time.perf_counter()
    coll, chip, coll_out, chip_out = {}, {}, {}, {}
    prep_lens = [2560]

    def _cap_diag(store, nm, fn):
        def _run():
            res_v = fn()
            store[nm] = res_v
            return res_v
        return _run

    if a.diag_coll:
        # довжина склеєного вектора програми Instinct prep: вектор стовбура + вектор хвоста + [aux, Σ, Σ] фішок
        ta_sh0 = jax.eval_shape(bl.tail, rest_tail_w, *TA, state["tau"], rtn0, xy0, pr0, mu0)
        L_prep = int(tvec_sh.shape[1] + ta_sh0[1].shape[1] + blk.av_w * blk.M)
        prep_lens = [L_prep, 2560]
        if a.synth != "off":
            prep_lens.append(int(tvec_sh.shape[1] + ta_syn[1].shape[1] + blk.av_w * blk.M))
        try:
            coll = coll_check.build(mesh, prep_lens)
            for k_, (fn_, _) in coll.items():
                jobs[f"diag.{k_}"] = _cap_diag(coll_out, k_, fn_)
        except Exception as e:  # noqa: BLE001
            emit(ev="diag_compile_err", errors={"diag.build": f"{type(e).__name__}: {e}"[:300]})
    if (a.diag_coll if a.diag_chip < 0 else a.diag_chip):
        try:
            chip = chip_check.build(mesh)
            for k_, (fn_, _) in chip.items():
                jobs[f"chip.{k_}"] = _cap_diag(chip_out, k_, fn_)
        except Exception as e:  # noqa: BLE001
            emit(ev="diag_compile_err", errors={"chip.build": f"{type(e).__name__}: {e}"[:300]})
    emit(ev="warm_stage", stage="jobs_ready", n=len(jobs), s=round(time.perf_counter() - _tw, 1))
    hbm_diag.report("jobs_built", emit, {"state": state, "jobs": jobs})
    times, errs = ms2.run_jobs(jobs, True, emit)
    hbm_diag.report("jobs_done", emit, {"state": state, "jobs": jobs, "coll_out": coll_out, "chip_out": chip_out})
    faulthandler.cancel_dump_traceback_later()
    if NF:
        nf_err = {k_: errs.pop(k_) for k_ in list(errs) if k_.startswith("nofast.")}
        if nf_err:                                   # набір без прискорень не скомпілювався — діагностика без нього
            emit(ev="perf_nofast_compile_err", errors=nf_err)
            NF = False
        else:
            step_syn_nf.block.keys["trunk"] = step_nf.block.keys.get("trunk")
    diag_errs = {}
    for ek in list(errs):
        if ek.startswith(("diag.", "chip.")):
            msg = errs.pop(ek)
            diag_errs[ek] = msg
            if ek.startswith("diag."):
                coll_out[ek[5:]] = {"exc": msg}
            else:
                chip_out[ek[5:]] = {"exc": msg}
    if diag_errs:
        emit(ev="diag_compile_err", errors=diag_errs)
    if coll:
        cr = coll_check.evaluate_results(coll, coll_out)
        emit(ev="diag_coll", L_prep=sorted(set(prep_lens)), results=cr,
             note="psum_in — старий prep (сесії 11–13: нулі на trn2), gather_in/nan — новий prep (mean_over_cores)")
        bad_c = [k_ for k_, v in cr.items() if not v["ok"] and "exc" not in v and (
            k_.startswith("gather_in") or k_.startswith("gather_nan") or k_ == "pmean_scalar"
            or (blk.mix_on and k_ == "psum_calc_2560"))]
        if bad_c:
            errs["diag_coll"] = f"колективи/шарди перед циклом дали хибне число: {bad_c}"
    if chip:
        chr_ = chip_check.evaluate_results(chip, chip_out)
        emit(ev="diag_chip", results={k_: {kk: vv for kk, vv in rv.items() if kk != "sub" or not rv["ok"]}
                                      for k_, rv in chr_.items()})
        bad_ch = [k_ for k_, v in chr_.items() if not v["ok"] and "exc" not in v]
        if bad_ch:
            errs["diag_chip"] = f"провалено апаратну самоперевірку trn/chip_check: {bad_ch}"
    if not errs:
        # Перевірка гонки nonlocal with_stats між паралельними потоками run_jobs: tail і tail_compact -> скінченні
        # статистики, tail_fast -> скінченний loss у rvec[0] і NaN у rvec[1:]
        def _tail_stats_ok(fn_t, expect_stats):
            rvec = fn_t(rest_tail_w, *TA, state["tau"], rtn0, xy0, pr0, mu0)[1]
            shs = getattr(rvec, "addressable_shards", None)
            arrs = [np.asarray(sh.data, np.float64).reshape(-1) for sh in shs] if shs else [np.asarray(rvec, np.float64).reshape(-1)]
            if expect_stats:
                return all(bool(np.all(np.isfinite(ar))) for ar in arrs)
            return all(bool(np.isfinite(ar[0]) and np.all(np.isnan(ar[1:]))) for ar in arrs)
        ts_ok = {"tail": _tail_stats_ok(bl.tail, True), "tail_fast": _tail_stats_ok(bl.tail_fast, False)}
        if bl.tail_compact is not None:
            ts_ok["tail_compact"] = _tail_stats_ok(bl.tail_compact, True)
        emit(ev="diag_tail_stats", ok=ts_ok)
        if not all(ts_ok.values()):
            errs["diag_tail_stats"] = f"гонка with_stats між tail/tail_fast у паралельному trace: {ts_ok}"
    emit(ev="compile_all", wall_s=round(time.perf_counter() - t0, 1), sum_s=round(sum(times.values()), 1), errors=errs,
         le_10min=bool(time.perf_counter() - t0 <= 600 and not errs))
    if errs:
        emit(ev="FATAL", msg="блоки не скомпілювались", blocks=list(errs))
        stop_ev.set()
        return 2
    if os.environ.get("TAIL_DIAG", "0") == "1":     # агент хвоста: одноразова звірка хвоста v6 зі старими ядрами
        from trn import tail_diag
        _mk = lambda: ms2.make_train_step2(cfg, consts, mesh, icfg, rollback=bool(a.rollback))
        _mk.current = step
        tail_diag.run(_mk, state, xy0, pr0, emit)
    # 29.11: звільнити ~5 ГіБ/ядро нульових буферів прогріву (racts0/dtail0/res0/h0 у замиканнях jobs) ДО першого кроку!
    import gc as _gc
    del jobs, h0, c10, g00, rtn0, TA
    if PTR:
        del on0
    if not a.perf_diag:
        coll_out.clear(); chip_out.clear()
    _gc.collect()
    hbm_diag.report("after_cleanup", emit, {"state": state})

    # ---- eval
    def run_eval(i_, force_ema=False):
        t0 = time.perf_counter()
        out = {}
        ev_capr = blk.capr_pair(state)[0]                    # з --fish_bal_lr — пари (capr, bias тексту); інакше capr
        use_ema = fema is not None and a.fish_ema_eval and (force_ema or not a.fish_ema_eval_every
                                                             or i_ % a.fish_ema_eval_every == 0)
        if use_ema:
            ema_l, ema_r = fema.eval_weights(state["layers"], state["routers"])
        for nm, bs in evals.items():
            # 26.11: нові набори (нові дані/мови) — лише раз на 1000 кроків, щоб eval не гальмував крок
            if nm not in ("mix", "code", "uk", "eos") and not (force_ema or i_ % 1000 == 0):
                continue
            w_, wo_, f_w, f_wo, n_f, mc_ = [], [], 0.0, 0.0, 0.0, []
            we_, f_we = [], 0.0
            for exy_, epr_ in bs:
                rw, h0_ = blk.eval_loss(state["rest"], state["layers"], state["routers"], exy_, epr_, state["tau"], fish=True,
                                        capr=ev_capr, mix_u=state["mix_u"])
                ro, _ = blk.eval_loss(state["rest"], state["layers"], state["routers"], exy_, epr_, state["tau"], fish=False,
                                      h0=h0_, capr=ev_capr, mix_u=state["mix_u"])
                rw, ro = np.asarray(rw, np.float64), np.asarray(ro, np.float64)
                w_.append(rw[0]); wo_.append(ro[0]); f_w += rw[1]; f_wo += ro[1]; n_f += rw[2]
                if use_ema:          # EMA фішок і роутера: той самий стовбур h0, та сама програма фішок
                    re_, _ = blk.eval_loss(state["rest"], ema_l, ema_r, exy_, epr_, state["tau"], fish=True, h0=h0_,
                                           capr=ev_capr, mix_u=state["mix_u"])
                    re_ = np.asarray(re_, np.float64)
                    we_.append(re_[0]); f_we += re_[1]
                if blk.mix_on:
                    # що дає --mix_ctx: та сама модель з фішками, але стала g чекпойнта (mix_w ckpt, mix_u = 0)
                    rc, _ = blk.eval_loss(dict(state["rest"], mix_w=mix_w_orig), state["layers"], state["routers"], exy_,
                                          epr_, state["tau"], fish=True, h0=h0_, capr=ev_capr,
                                          mix_u=blk.ext_mix_u(np.zeros((cfg.d,), np_dt), np.asarray(mix_w_orig)))
                    mc_.append(float(np.asarray(rc, np.float64)[0]))
            out[nm] = float(np.mean(w_))
            out[nm + "_nofish"] = float(np.mean(wo_))
            out[nm + "_fish_gain"] = out[nm + "_nofish"] - out[nm]
            out[nm + "_first128"] = f_w / max(n_f, 1.0)
            out[nm + "_first128_nofish"] = f_wo / max(n_f, 1.0)
            out[nm + "_first128_gain"] = out[nm + "_first128_nofish"] - out[nm + "_first128"]
            out[nm + "_first128_words"] = int(n_f)
            if use_ema:
                out[nm + "_ema"] = float(np.mean(we_))
                out[nm + "_ema_fish_gain"] = out[nm + "_nofish"] - out[nm + "_ema"]
                out[nm + "_ema_first128"] = f_we / max(n_f, 1.0)
                out[nm + "_ema_minus_raw"] = out[nm + "_ema"] - out[nm]
            if mc_:
                out[nm + "_mixctx_gain"] = float(np.mean(mc_)) - out[nm]
        out["fish_gain"] = out.get("mix_fish_gain")
        out["fish_steps"] = i_ - fish_start                     # для сторожа падіння (--guard_fall_warm)
        out["capr"] = [round(float(np.asarray(c_)[0]), 5) for c_ in state["capr"]]
        if use_ema:
            out["ema_n_upd"] = fema.n_upd
        if blk.bal:
            out["fish_bias_absmax"] = [round(float(np.max(np.abs(np.asarray(r_)))), 5) for lay_ in state["fbias"] for r_ in lay_]
        if blk.mix_on:
            out["mix_u_norm"] = round(float(np.linalg.norm(np.asarray(state["mix_u"], np.float64))), 5)
            if blk.ptr_nw:   # --ptr_gate_learn: навчена довіра позицій лише з вказівником (логіти за кошиком bk)
                out["ptr_gate_w"] = (np.asarray(state["rest"]["mix_w"], np.float32)[0] + float(cfg.ptr_gate_lr_mul)
                                     * np.asarray(state["mix_u"], np.float32)[cfg.d:]).round(3).tolist()
        emit(ev="eval", step=i_, s=round(time.perf_counter() - t0, 1),
             **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()})
        return out

    # ---- чекпойнт
    cur = {"st": None, "rs": None}

    def checkpoint(sync=False):
        if saver.busy():
            if not sync:
                return False
            saver.wait()
        st_snap = dict(state)
        meta = {"step": st_snap["step"], "fish_start": fish_start, "data_state": cur["st"], "remind": cur["rs"],
                "rollback": None if rb is None else {"lema": rb.lema.tolist(), "cool": rb.cool.tolist(), "n_hits": rb.n_hits},
                "args": vars(a), "main5_from": imeta.get("src"), "variant": a.variant,
                "heldout_last": dict(ho.last)}
        if flog is not None:
            meta["fish_load"] = flog.state_dict()
        _tro = st_snap["opt"].get("trunk") if isinstance(st_snap.get("opt"), dict) else None
        if _tro is not None and "dry_left" in _tro:
            meta["trunk_dry_left"] = int(_tro["dry_left"])
        ema_snap = fema.tree() if (fema is not None and a.fish_ema_ckpt) else None
        # 06.12 (hunt2): минуле SBH-схеми (метрики межі B_T/C_T/O_T/V_T, g0, M_metric) — у чекпойнт. Без нього resume
        # з живого чекпойнта стартував з init_past (нульові метрики, 0 сухих кроків) → градієнт стовбура через нульові
        # метрики на перших живих кроках (шок, якого сухі кроки мали уникати).
        sp_snap = (blk._stefan_box.get("past") if getattr(blk, "stefan_mode", 0) > 0 else None)
        if sp_snap is not None:
            meta["stefan_step"] = int(blk._stefan_box.get("step", 0))
        if ema_snap is not None:
            meta["fish_ema"] = fema.meta()

        def get_tree():
            tr = {"layers": st_snap["layers"], "routers": st_snap["routers"], "tau": st_snap["tau"],
                  "capr": st_snap["capr"],
                  "opt": {"small": st_snap["opt"]["small"], "fish": st_snap["opt"]["fish"],
                          "router": st_snap["opt"]["router"]}}
            if "fbias" in st_snap:
                tr["fbias"] = st_snap["fbias"]
            if ema_snap is not None:
                tr["ema"] = ema_snap
            if sp_snap is not None:
                tr["stefan_past"] = sp_snap
            if blk.mix_on:
                tr["mix_u"], tr["mix_w"] = st_snap["mix_u"], st_snap["rest"]["mix_w"]
                tr["opt"]["mixu"] = st_snap["opt"]["mixu"]
            if "trunk_opt" in st_snap:
                tr["trunk_opt"] = st_snap["trunk_opt"]
            tro_st = st_snap["opt"].get("trunk")
            if tro_st is not None:
                if "dry_left" in tro_st:        # ще сухі кроки: стан як пакет до розморожування (+ лічильник у meta)
                    tr["trunk_opt"] = {k_: tro_st[k_] for k_ in ("m", "cs", "cols")}
                else:
                    tr["opt"]["trunk"] = {"m": tro_st["m"], "cs": tro_st["cs"]}
                    tr["rest"] = st_snap["rest"]
            out_tr = jax.device_get(tr)
            if getattr(blk, "emb_stripe", False) and getattr(blk, "unstripe_emb_np", None) is not None:
                _sh_s = jax.sharding.NamedSharding(mesh, S)
                if "rest" in out_tr and "emb" in out_tr["rest"] and getattr(st_snap["rest"]["emb"], "sharding", None) == _sh_s:
                    out_tr["rest"]["emb"] = blk.unstripe_emb_np(out_tr["rest"]["emb"])
                if ("trunk" in out_tr.get("opt", {}) and "emb" in out_tr["opt"]["trunk"].get("m", {})
                        and getattr(st_snap["opt"]["trunk"]["m"]["emb"], "sharding", None) == _sh_s):
                    out_tr["opt"]["trunk"]["m"]["emb"] = blk.unstripe_emb_np(out_tr["opt"]["trunk"]["m"]["emb"])
                if ("trunk_opt" in out_tr and "emb" in out_tr["trunk_opt"].get("m", {})
                        and getattr(st_snap["opt"]["trunk"]["m"]["emb"], "sharding", None) == _sh_s):
                    out_tr["trunk_opt"]["m"]["emb"] = blk.unstripe_emb_np(out_tr["trunk_opt"]["m"]["emb"])
            return out_tr
        saver.submit(get_tree, st_snap["step"], meta)
        if sync:
            saver.wait()
        return True

    spot = ck.SpotWatch(emit=emit)
    stop_reason, exit_code = None, 0

    if getattr(a, "fish_diag", 0):
        from trn import fish_diag
        for _try in range(4):
            b_fd, _, _ = get_batch()
            if not b_fd["_syn"]:
                break
        if not b_fd["_syn"]:
            state = fish_diag.run(emit, jax, ms2, step, cfg, consts, mesh, icfg, state, dict(b_fd, lr=lr_of(i)),
                                  reps=int(a.fish_diag))
            i += 1
        else:
            emit(ev="fish_diag", err="немає несинтетичного батча за 4 спроби")

    if a.perf_diag:
        from trn import perf_diag
        t_pd = time.perf_counter()
        sets = [("fast" if a.fast_all else "base", step, step_syn, state, None)]
        if NF:
            sets.append(("nofast", step_nf, step_syn_nf, state_nf, env_nf))
        state, i = perf_diag.run(a, emit, jax, ms2, sets, get_batch, lr_of, i, toks, coll=coll, chip=chip, dq=dq,
                                 known_env=fast_flags.KNOWN_ENV)
        emit(ev="perf_done", s=round(time.perf_counter() - t_pd, 1), step=i)
        if a.perf_exit:
            stop_ev.set()
            emit(ev="RESULT", status="perf_diag", step=i, steps_run=0, minutes=round((time.time() - t_start) / 60, 1))
            return 0

    # ---- цикл
    ev_hist = []
    if a.eval_every:
        ev_hist.append(run_eval(i))
    pending = [(b0, st0, rs0)]
    walls, t_last = [], None
    n_run, n_fish0 = 0, i - fish_start
    t_ckpt = time.perf_counter()
    win_tok, win_t = 0, 0.0
    modes = ([(False, True)] * a.compare_modes + [(True, False)] * a.compare_modes) if a.compare_modes else []
    t_loop = time.perf_counter()
    guard_seen = {}
    rare_cum = {}
    live_chk = 0
    while True:
        if pending:
            b, st_d, rs_d = pending.pop()
        else:
            def on_idle():
                """Даних немає: ран живий. Стан = після останнього кроку, тож чекпойнт тут такий самий правильний."""
                nonlocal t_ckpt
                if spot.notice is not None:
                    return True
                if a.max_minutes and (time.perf_counter() - t_loop) / 60 >= a.max_minutes:
                    return True
                if n_run and saver.last_ok != i and time.perf_counter() - t_ckpt >= a.ckpt_every_s and checkpoint():
                    t_ckpt = time.perf_counter()             # не записався (S3 ще лежить) — наступна спроба через ckpt_every_s
                return starved_s() > a.data_wait_max_min * 60
            t_g = time.perf_counter()
            data_wait_event()
            try:
                got = get_batch(on_idle)
                if got is None:
                    if spot.notice is not None:
                        emit(ev="spot_ckpt", step=i, msg="попередження AWS: негайний чекпойнт (під час очікування даних)")
                        checkpoint(sync=True)
                        stop_reason, exit_code = "spot", 0
                    elif starved_s() > a.data_wait_max_min * 60:
                        stop_reason, exit_code = f"сховище даних недоступне {starved_s() / 60:.0f} хв", 3
                        emit(ev="data_unavailable", step=i, reason=stop_reason)
                    else:
                        stop_reason = "max_minutes"
                    break
                b, st_d, rs_d = got
                idle = time.perf_counter() - t_g
                if idle > 2.0:                           # пауза даних — не швидкість кроку (сторож швидкості її не бачить)
                    emit(ev="data_pause", step=i, s=round(idle, 1))
                    if t_last is not None:
                        t_last += idle
            except data.Exhausted as e_x:               # 08.12: корпус дочитано — чистий кінець з чекпойнтом, а не падіння
                emit(ev="data_exhausted", step=i, reason=str(e_x))
                stop_reason, exit_code = "data_exhausted", 3
                break
        b = dict(b, lr=lr_of(i))
        timing = bool(modes) and not b["_syn"]
        if b["_syn"]:
            # синтетика (5%): хвіст зі статистиками (remind_hit/n для сходинок), стовбур — розщеплений
            # (сесія 12: повний стовбур на синтетиці коштував +360 мс на 5% кроків; статистики хвоста безкоштовні)
            split, stats = bool(a.split), True
        elif modes:
            split, stats = modes.pop(0)
        else:
            stats = (i % a.stats_every == 0)
            split = bool(a.split) and not (a.rope_stats_every and i % a.rope_stats_every == 0)
        fn = step_syn if b["_syn"] else step
        _tro = state["opt"].get("trunk") if isinstance(state.get("opt"), dict) else None
        dry = bool(isinstance(_tro, dict) and "dry_left" in _tro)   # 06.12: сухий крок прогріву стовбура — інший, повільніший шлях
        tw = time.perf_counter()
        state, m = fn(state, b, timing=timing, split=split, stats=stats)
        now = time.perf_counter()
        if _tro is not None and live_chk < 3:
            # 06.12: перехід сухий->живий. На сухих кроках m/cs стовбура ніхто не бачить, а NaN видно лише в loss через крок
            # (trn_1206_1809, 62406). Останній сухий і два перші живі кроки: поіменно, де не скінченне (кілька секунд, 3 рази)
            _t2 = state["opt"].get("trunk")
            _still_dry = bool(isinstance(_t2, dict) and "dry_left" in _t2)
            if not _still_dry or n_run == 0:      # 07.12: і після ПЕРШОГО сухого — видно, чи m/метрики зіпсовано ще до живого кроку
                live_chk += 0 if _still_dry else 1
                _bad = nonfinite_leaves({"rest": state["rest"], "trunk": _t2, "tau": state["tau"],
                                         "past": (getattr(step.block, "_stefan_box", None) or {}).get("past")})
                emit(ev="live_check", step=i + 1, dry=dry, n_bad=len(_bad), bad=_bad[:40], s=round(time.perf_counter() - now, 2))
                if _bad:
                    stop_reason, exit_code = "NAN", 4
                    break
                now = time.perf_counter()
        if hbm_diag.ON and n_run < 3:
            hbm_diag.report(f"step{n_run}", emit, {"state": state, "m": m})
        i += 1
        n_run += 1
        cur["st"], cur["rs"] = st_d, rs_d
        if fema is not None:
            fema.maybe_update(i, state["layers"], state["routers"])
        if flog is not None:
            flog.note_step(b["card"])
            if "av_rows" in m:                       # --fish_bal_lr: точне навантаження кожного кроку (без нових передач)
                flog.add(b["card"], fload.loads_from_av(m["av_rows"], blk.M, E, blk.av_w), True)
            elif stats:                              # без нього — кроки зі статистиками (вибірка)
                flog.add(b["card"], [np.asarray(l_) for l_ in m["fb"]["loads"]], False)
        loss = m["loss"]
        wall = (now - t_last) if t_last is not None else None
        t_last = now
        if wall is not None and not timing and not dry:     # сухі кроки (--trunk_dry) не входять у швидкість
            walls.append(wall)
            win_tok += toks
            win_t += wall
        rec = dict(ev="step", i=i, loss=round(loss, 5), syn=b["_syn"], card=b["card"], lr=float(b["lr"]),
                   wall_ms=None if wall is None else round(wall * 1e3, 1),
                   tok_s=None if (wall is None or timing) else round(toks / wall, 1), split=split, stats=stats,
                   rollback=m.get("rollback"), remind_rows=b["_rows"], fish_steps=i - fish_start,
                   loss_parts=[round(v, 5) for v in m.get("loss_parts", [])])
        if dry:
            rec["dry"] = True
        # 08.12: рідкісні цілі — точний лічильник хоста КОЖНОГО кроку (rare_drop чипа — лише кроки зі статистиками, раз на 50,
        # і часто це англійська, де він справді 0): частка рідкісних цілей без точного слова, накопичено за видами тексту
        if not b["_syn"]:
            rc_ = rare_cum.setdefault(int(b["card"]), [0, 0, 0, 0])
            for j_, v_ in enumerate((1, b["_rare"]["rare"], b["_rare"]["unsampled"], int(b["_rare"]["big"]))):
                rc_[j_] += v_
            rec["rare_unsampled"] = round(b["_rare"]["unsampled"] / max(b["_rare"]["rare"], 1), 5)
            rec["rare_big"] = b["_rare"]["big"]
            rec["rare_unsampled_by_card"] = {c_: round(v_[2] / max(v_[1], 1), 5) for c_, v_ in sorted(rare_cum.items())}
        if timing:
            rec["phase_ms"] = {k: round(v * 1e3, 1) for k, v in m["phase_s"].items()}
        if stats and getattr(blk, "stefan_mode", 0) > 0 and blk._stefan_box["past"] is not None:
            rec["stefan_g0"] = [round(float(v), 3) for v in np.asarray(jax.device_get(blk._stefan_box["past"]["g0"]))]
        if stats or timing or i % a.log_every == 0:
            if stats:
                lg = (step_syn if b["_syn"] else step).logs(m)
                rec["loss_host"] = round(lg["loss_host"], 5)          # звірка: втрата з тих самих векторів на хості
                if abs(loss - lg["loss_host"]) > a.loss_tol * abs(lg["loss_host"]) + 1e-5 and not guard_seen.get("loss"):
                    # сесії 11–13: Instinct на trn2 бачив втрату 0 (psum у prep) — без правильної втрати несподіванка,
                    # очікування, картки й відкатник мертві
                    guard_seen["loss"] = True
                    emit(ev="guard", kind="loss_mismatch", reason=f"втрата Instinct {loss:.5f} ≠ хост {lg['loss_host']:.5f}",
                         step=i, mode=a.guard_mode, loss_parts=m.get("loss_parts"))
                    if a.guard_mode == "stop" and stop_reason is None:
                        stop_reason, exit_code = f"втрата Instinct {loss:.5f} ≠ хост {lg['loss_host']:.5f}", 3
                # сесії 11–12 (neuron): скалярний вихід втрати читався як 0.0 — скаляри стану Instinct (n_step, seed_t,
                # картка…) теж скалярні виходи; пишемо їх, щоб побачити, чи живуть вони на пристрої. Та ще перевіряємо
                # збіг усіх адресованих шардів replicated-стану (small-скаляри, capr, tau), а не лише шард-0.
                rec["inst"] = {k_: float(np.asarray(v_)) for k_, v_ in state["opt"]["small"].items() if np.ndim(v_) == 0}
                if W > 1:
                    rep_items = [(f"small.{k_}", v_) for k_, v_ in state["opt"]["small"].items() if np.ndim(v_) == 0]
                    rep_items += [(f"capr.{j_}", v_) for j_, v_ in enumerate(state["capr"])] + [("tau", state["tau"])]
                    bad_sh = {}
                    for nm_, arr_ in rep_items:
                        shs_ = getattr(arr_, "addressable_shards", None)
                        if shs_ and len(shs_) > 1:
                            vs_ = [np.asarray(sh_.data, np.float64) for sh_ in shs_]
                            df_ = max(float(np.max(np.abs(v_ - vs_[0]))) for v_ in vs_[1:])
                            if not np.isfinite(df_) or df_ > 1e-4:
                                bad_sh[nm_] = df_
                    if bad_sh and not guard_seen.get("shard"):
                        guard_seen["shard"] = True
                        emit(ev="guard", kind="shard_mismatch", reason=f"розбіжність шардів replicated-стану: {bad_sh}",
                             step=i, mode=a.guard_mode)
                        if a.guard_mode == "stop" and stop_reason is None:
                            stop_reason, exit_code = f"розбіжність шардів: {bad_sh}", 3
                gn = lg["gnorm_fish"][0]
                rec.update(terms={k: round(v, 5) for k, v in lg["terms"].items()},
                           stats={k: round(v, 5) for k, v in lg["stats"].items()},
                           gnorm={"down_max": float(gn[:, 0].max()), "up_max": float(gn[:, 2].max()),
                                  "norm_max": float(gn[:, 1].max()), "dead_up": int((gn[:, 2] == 0).sum())})
                if "rare_full_add" in rec["stats"]:            # RCW=1: rare_drop — з хоста (частка всіх слів, як було)
                    rec["stats"]["rare_drop"] = round(b["_rare"]["unsampled"] / float(toks), 5)
                if rem_x is not None and rem_x.pack and b["_syn"] and "remind_n" in lg["stats"]:
                    rh, rn = lg["stats"].get("remind_hit", 0.0), lg["stats"]["remind_n"]
                    na = float(rn) * W * cfg.B * cfg.remind_q
                    msg = rem_x.observe(b["_n"], rh / max(rn, 1e-9) * na, na)
                    if msg:
                        emit(ev="remind", msg=msg)
            if win_t > 0:
                rec["tok_s_window"] = round(win_tok / win_t, 1)
                win_tok, win_t = 0, 0.0
            rec["elapsed_min"] = round((time.time() - t_start) / 60, 2)
            if flog is not None and flog.last is not None and ("av_rows" in m or stats):
                rec["fish_load"] = {k_: round(v_, 5) for k_, v_ in flog.step_stats().items()}
            emit(**rec)
        if emb_fit is not None and i % 1000 == 0:
            emit(ev="emb_fit", step=i, bad_shards=list(data.BAD_SHARDS)[-20:], **emb_fit.stats())
        if flog is not None and a.fish_load_every and i % a.fish_load_every == 0:
            emit(ev="fish_load", step=i, **flog.report())
        if not np.isfinite(loss):
            stop_reason, exit_code = "NAN", 4
            break
        def guard(reason, kind):
            """observe — лише подія (перевірочна сесія); stop — зупинка з чекпойнтом, STOP і питанням до Стефана."""
            nonlocal stop_reason, exit_code
            emit(ev="guard", kind=kind, reason=reason, step=i, fish_steps=i - fish_start, mode=a.guard_mode)
            if a.guard_mode == "stop" and stop_reason is None:
                stop_reason, exit_code = reason, 3
        # сторож швидкості (≥ --min_tok_s, на тренуванні 500000; середнє вікна --speed_window кроків)
        sp_reason, _ = guards.speed_check(walls, toks, a.min_tok_s, a.speed_warm, a.speed_window)
        if sp_reason and not guard_seen.get("speed"):
            guard(sp_reason, "speed")
            guard_seen["speed"] = a.guard_mode == "observe"
        # eval і сторожі внеску фішок
        if a.eval_every and i % a.eval_every == 0 and stop_reason is None:
            ev = run_eval(i)
            if a.guard_test_seq:                                # тест сторожа (ПК): підмінена крива лише для сторожа
                seq = [float(v) for v in a.guard_test_seq.split(",")]
                ev = dict(ev, mix_fish_gain=seq[min(len(ev_hist), len(seq) - 1)], eos_fish_gain=seq[min(len(ev_hist), len(seq) - 1)])
            ev_hist.append(ev)
            t_last = time.perf_counter()                        # час eval — окремо (подія eval, поле s), не в кроці
            if (i - fish_start) >= a.fish_gain_warm and ev.get("fish_gain") is not None and ev["fish_gain"] <= a.fish_gain_min:
                guard(f"fish_gain {ev['fish_gain']:.4f} ≤ {a.fish_gain_min} після {i - fish_start} кроків фішок", "fish_gain_min")
            if a.guard_fall:
                fr, fset = guards.fall_check(ev_hist, eps=a.guard_fall_eps, warm=a.guard_fall_warm)
                if fr and guard_seen.get("fall") != len(ev_hist):
                    guard("ПИТАННЯ ДО СТЕФАНА: " + fr, "fall_" + fset)
                    guard_seen["fall"] = len(ev_hist)
        if a.until_fish_steps and (i - fish_start) >= a.until_fish_steps:
            stop_reason = stop_reason or "until_fish_steps"
        # чекпойнт за часом / попередження spot
        if spot.notice is not None:
            emit(ev="spot_ckpt", step=i, msg="попередження AWS: негайний чекпойнт")
            checkpoint(sync=True)
            stop_reason, exit_code = "spot", 0
        elif time.perf_counter() - t_ckpt >= a.ckpt_every_s and checkpoint():
            t_ckpt = time.perf_counter()
        if a.max_steps and n_run >= a.max_steps:
            stop_reason = stop_reason or "max_steps"
        if a.max_minutes and (time.perf_counter() - t_loop) / 60 >= a.max_minutes:
            stop_reason = stop_reason or "max_minutes"
        if stop_reason:
            break
    stop_ev.set()
    if flog is not None:
        emit(ev="fish_load", step=i, final=True, **flog.report())
    if stop_reason != "spot":
        if a.eval_every and stop_reason in ("max_steps", "max_minutes", "until_fish_steps") and i % a.eval_every:
            run_eval(i, force_ema=True)
        if exit_code == 4:
            # 24.11: NaN — не пишемо зіпсований стан (ротація keep=2 стерла б добрий чекпойнт, resume підхопив би NaN)
            if saver.busy():
                saver.wait()
            emit(ev="ckpt_skip", reason="NAN: останній добрий чекпойнт лишається", last_ok=saver.last_ok)
        elif a.final_ckpt or exit_code == 3:
            checkpoint(sync=True)
        elif saver.busy():
            saver.wait()
    if exit_code == 3:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
        open(os.path.join(os.path.dirname(a.log) or ".", "STOP"), "w", encoding="utf-8").write(stop_reason)
    med = float(np.median(walls[1:])) if len(walls) > 1 else float("nan")
    emit(ev="RESULT", status=stop_reason, step=i, steps_run=n_run, fish_steps=i - fish_start,
         step_ms_median=round(med * 1e3, 1), tok_s_median=round(toks / med, 1) if len(walls) > 1 else None,
         ckpt_last=saver.last_ok, ckpt_err=saver.err, minutes=round((time.time() - t_start) / 60, 1),
         rollback_hits=getattr(rb, "n_hits", None))
    return exit_code


def build_reminders(margs, cfg, W, data):
    """data.Reminders з аргументами головного прогону — та сама логіка, що train_tpu.main (рядки 1050–1112)."""
    if not margs.remind or margs.remind <= 0:
        return None
    a = margs
    _L = 2 * a.remind_q + 2
    _mx = cfg.T + 1 - 2 * _L
    _w = max(cfg.window, getattr(cfg, "rope_win", 0))
    dmin = _w + _L
    lad = None
    if a.remind_ladder == "auto":
        lad = sorted({v for v in (int(1.5 * _w), 2 * _w, 4 * _w, 8 * _w, 16 * _w, 32 * _w, 64 * _w, 128 * _w)
                      if dmin < v < _mx} | {_mx})
    elif a.remind_ladder:
        lad = [int(v) for v in a.remind_ladder.split(",")]
    rem_x = data.Reminders(a.remind, cfg.T, n=a.remind_q, dist=a.remind_dist or dmin, tok0=a.remind_tok0, seed=a.seed,
                           V=cfg.V, p0=a.remind_p0, warm=a.remind_warm, decay=a.remind_decay, ladder=lad,
                           thr=a.remind_thr, win=a.remind_win, lag=3 + 2,
                           dmin=0 if (lad and a.remind_ladder != "auto") else dmin, synth=a.remind_synth,
                           pack=a.remind_pack and a.remind_synth > 0, pack_round=a.remind_pack_round, pack_mult=W,
                           doc_eos=getattr(cfg, "rope_doc_eos", -1), near=a.remind_near, near_max=max(0, _w - _L),
                           strict=bool(a.remind_strict and a.remind_pack),
                           pack_frac=[float(v) for v in a.remind_pack_frac.split(",")] if a.remind_pack_frac else None,
                           win_ref=_w, blank=bool(a.remind_blank), tail=bool(getattr(a, "remind_tail", False)))
    if a.remind_mix:
        rem_x.mix_fracs = [float(v) / 100.0 for v in a.remind_mix.split(",")]
        rem_x.mix_len = int(a.remind_mix_len)
    if getattr(a, "remind_same_fmt", False):
        rem_x.same_fmt = True
    if getattr(a, "remind_per_row", 1) > 1 or getattr(a, "remind_far_log", -1.0) >= 0:
        rem_x.per_row = max(1, int(a.remind_per_row))
        rem_x.far_log = float(a.remind_far_log) if a.remind_far_log >= 0 else 1.0 - rem_x.near
    if getattr(a, "remind_far_frac", -1.0) >= 0:
        rem_x.far_frac, rem_x.far_win = float(a.remind_far_frac), int(cfg.window)
    return rem_x


if __name__ == "__main__":
    sys.exit(main())
