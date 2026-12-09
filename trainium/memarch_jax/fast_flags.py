"""Набори прапорців прискорення кроку (зведення 21.11: стовбур, хвіст, фішки, оптимізатор).

Прапорці стовбура й оптимізатора читаються з os.environ (частина — під час імпорту rope_v4), тож apply_env() треба
викликати ДО імпорту memarch_jax.model / trn.meshstep2 (train_trn.main робить це одразу після розбору аргументів).
Кожен прапорець вимкнено за замовчуванням; без них поведінка побітово та сама, що до зведення.

Стовбур (ptr_copy, гілка ptr_copy7/fix12): RCE=2 — злите NKI-ядро lse CE-оцінок ptr (celse_nki.ce_ms2);
RS5=2 — консенсус ptr з імовірностей основної уваги; R4P/NDP — увага стовбура блоками window/4 і o=(e·v)/l;
RAM/RHG — max+індекс одним top-1, h02 вибіркою; NDR — трос без ділення по (H,Q,T); RCP — блок 0 лише Q якорів;
RIG/RIR — одна вибірка induct_in; RTK=6 — каскад top-k порогу троса; RKT — збір ланок 1-D gather; RKX/RFP — пошуки
по 4/2 біти за крок; RBM/RNC — статичні маски numpy-константами; RMX/RMX2/RSM/RSN — max/суми через top-1 і PE;
RIX — take замість індексації рядків таблиці зсувів; RNL/RNR/RRT — LNC=2 NKI-ядра локальної уваги, Flash-RoPE Read і
злитої маршрутизації троса; RAC/RLW/RLF/RL4 — архітектурно-зберігальні прапорці стовбура (≤83 мс).
Оптимізатор (гілка opt1): RNK=1 — NKI-ядра Instinct для fish.down/fish.up (inst_nki), RNK_FUSE (типово = RNK) —
prep_h + upd_fish + merge_fin_r однією програмою."""
import os

# 22.11: набір зміряно повною компіляцією стовбура (ptr_copy) на ПРАВИЛЬНОМУ HLO (повні константи): perfsim 134.8 мс проти
# 206.8 мс без прапорців. RTK=6 і RMX у наборі шкодять (+15 / +18 мс: TopK на великих незлитих тензорах примушує їх
# вивантажувати/транспонувати, а GPSIMD-редукції, які лікував RMX, у наборі вже прибирають RBM/RSM) — у коді лишились,
# у набір не входять.
# Повний робочий набір стовбура (перевірено повним perf_sim + loss на чекпойнті 39000):
# без прапорців — побітово як було; RAC=1 (A=1024, +0.000% loss), RFE=1 (double_row FP8 e5m2 лінійні шари
# стовбура + злитий QKV+RoPE+transpose + O_ht, -0.041% main loss на ckpt 39000).
TRUNK_EXACT_ENV = dict(RCE="2", RS5="2", R4P="1", NDP="1", RAM="1", NDR="1", RCP="1", RIG="1", RHG="1", RKT="1",
                       RKX="1", RFP="1", RIR="1", RBM="1", RNC="1", RMX2="1", RSM="1", RSN="1", RIX="1", RNL="1",
                       RQP="1", RNR="1", RRT="1")
# 25.11 (рішення власника): RAC (A=1024) відкочено — 2048 якорів оптимальне; RAC лишається окремим вимкненим прапорцем
TRUNK_ARCH_ENV = dict(RFE="1")
TRUNK_ENV = dict(TRUNK_EXACT_ENV, **TRUNK_ARCH_ENV)
TRUNK_FAST_ENV = dict(TRUNK_ENV)
KNOWN_EXTRA = ("CCNC", "WARM_AOT", "NKIF", "RTK", "RMX", "RLW", "RLF", "RL4", "TRUNK_DIAG", "RAC",
               "RBW", "RBF", "RSH", "RG16", "RT4", "RTS", "RBS", "RQA", "RHC", "RHK", "RCX", "REC", "RSA", "RP2U", "RKG",
               "RST", "RST_DELAY", "RST_SUBT", "RST_TACT", "RST_TILE", "RST_CG",
               "RST_SPAGH", "RST_ROCHE", "RST_DRAG", "RST_QKV", "RST_TJET", "RST_LA0V", "RST_CTX", "RST_VPULL",
               "FA8", "RW8", "RSF", "RFT", "FF8", "FB8", "FRN",
               "TNF8", "TNW", "TNK", "TNB", "TNJ", "TNY", "TNT",
               "RFOPT", "RPAG", "RPAG_FIN", "REMB", "RST_OVL", "RTR_FAST", "RHEAD", "RHYP", "RHU", "REC_CAP", "RSB", "RSV", "RCW", "RCB", "RCB_THR")
# 04.12 Фінальна конфігурація 10-NEFF Hyperop (100% розморожений стовбур + голова 131K, RHC=0, RHU=1, 0 урізань;
# 382.49 мс perf_sim ≈ 415.8 мс на чипі = 1.261M tok/s > 1.25M; qstand -0.39%/-0.50% vs Seq_bwd100; 4-ядерний RHU=1 max_diff=0.0):
UNFRZ_FINAL_ENV = dict(
    RBW="1", RBF="2", RT4="1", RSH="1", RG16="1", RST="2", RHC="0",
    RFE="1", RCX="1", RHK="1", REC="1", REC_CAP="96", RSA="1", RP2U="1", RW8="0",
    RSF="1", RFT="1", FF8="1", FB8="1", FRN="1",
    TNF8="1", TNW="1", TNK="1", TNB="1", TNJ="1", TNY="1",
    RFOPT="1", REMB="1", RPAG="1", RTR_FAST="1", RST_OVL="1", RHEAD="1", RHYP="1", RHU="1", RSB="1", RSV="1", RCW="1", RCB="0", RCB_THR="0.06",
    CCNC="1",       # 05.12: без злиття all_gather у coalesced CC-op (NEURON_PJRT_INTERNAL_ALL_GATHER_COMBINER_THRESHOLD_IN_BYTES=0) (сегфолт 04.12, див. _tmp/segfault_report.md)
    NKIF="1",       # 05.12: NKI не тримає кадри місця виклику (JaxKernel._invocation_frame) → без ~15 ГіБ/ядро «прилиплих» тензорів і росту ~1 ГіБ/крок (OOM HBM trn_1205_1945, _tmp/hbm_report.md)
    WARM_AOT="1",   # 05.12: warm-jobs — паралельно лише компіляція, перевірочні виконання по одному (OOM HBM 29.11 / сегфолт 04.12)
)
OPT_ENV = dict(RNK="1")
# --opt_nki 2 (злиття 25.11): рекомендований набір агента оптимізатора (perf_sim злитої програми 6.281 мс проти 13.95;
# якість — у межах шуму). Без --opt_nki 2 / цих прапорців — як було. RNK_DIAG сюди не входить (через --fast_env).
# 24.11 (прогін trn_1124_2051): RNK_DMASR=1 вимкнено — fma-DMA SR-переносу з кроком 2/4 елементи дає ~1.99e8 дескрипторів
# у кільці qSPIO0 (1368 блоків × 131072) при межі рантайму 16 777 200 на кільце → fused_p2 не завантажується на чип
# («Descriptor limit reached … Failed to load NN»). Без нього: 446 дескрипторів, perf_sim 7.29 мс (було 6.24), та сама математика.
OPT_REC_ENV = dict(RNK="1", RNK_P2="1", RNK_P2LO="1", RNK_P2JK="1", RNK_DMASR="0", RNK_ICH="1", RNK_TABH="1",
                   RNK_TABW="1", RNK_P1="1", RNK_P2M="1", RNK_COLN="1", RNK_DQ="3", RNK_GLUE="1", RNK_GGPE="1",
                   RNK_WQ="g", RNK_MFALT="1", RNK_MFCB="1", RNK_HPF="1")
DIAG_ENV = ("TAIL_DIAG", "TAIL_DIAG_REPS", "TAIL_DIAG_TOL", "RNK_DIAG", "RNK_DIAG_STEPS", "RNK_DIAG_EVERY", "RNK_DIAG_CMP")
# усі прапорці фішок (гілка fish2 + opus_fish 23.11: fish_dnorm_dup, fish_xe_word; 24.11: fish_y_bf16w, fish_ddn_x1, fish_nki_dup), окрім необов'язкового fish_ddn_x3
FISH_FLAGS = ("fish_fast_bwd", "fish_no_remat", "fish_reuse_gnorm", "fish_save_ye", "fish_local_norm",
              "fish_pipe_a2a", "fish_fast_cumsum", "fish_dnorm_dup", "fish_xe_word", "fish_y_bf16w", "fish_ddn_x1", "fish_nki_dup", "fish_route_hw")
KNOWN_ENV = tuple(TRUNK_ENV) + KNOWN_EXTRA + ("RNK", "RNK_FUSE") + tuple(k for k in OPT_REC_ENV if k != "RNK") + DIAG_ENV


def parse_env(spec):
    """"K=V,K2=V2" → dict; дозволені лише відомі прапорці (KNOWN_ENV)."""
    out = {}
    for it in (x.strip() for x in (spec or "").split(",")):
        if not it:
            continue
        k, _, v = it.partition("=")
        k = k.strip()
        if k not in KNOWN_ENV:
            raise ValueError(f"невідомий прапорець прискорення {k!r}; відомі: {', '.join(KNOWN_ENV)}")
        out[k] = v.strip()
    return out


def build_env(trunk=False, opt=False, extra="", unfrz_final=False):
    env = {}
    if trunk == 2:
        env.update(TRUNK_FAST_ENV)
    elif trunk:
        env.update(TRUNK_ENV)
    if opt == 2:
        env.update(OPT_REC_ENV)
    elif opt:
        env.update(OPT_ENV)
    if unfrz_final:
        env.update(UNFRZ_FINAL_ENV)
    env.update(parse_env(extra))
    return env


CCNC_ENV = {"NEURON_PJRT_INTERNAL_ALL_GATHER_COMBINER_THRESHOLD_IN_BYTES": "0"}


def apply_env(env):
    """Записати прапорці в os.environ (до імпорту моделі). → те, що записано."""
    for k, v in env.items():
        os.environ[k] = str(v)
    # CCNC=1 (05.12): вимкнути NeuronAllGatherCombiner у libneuronpjrt. Інакше незалежні all_gather (RPAG/RPAG_FIN:
    # кожен ключ блоку + префетч наступного) зливаються в один варіадичний all-gather → neuronx-cc робить з нього
    # «coalesced» CC-op (neff_coalesced_ccops, CCGrp по 8 тензорів). Таких NEFF до 04.12 не було жодного (325 NEFF
    # 16–18.11 — 0), 04.12 — 5 (trunk_a/b, ev.trunk, tail/_bwd_f, fish_p2_tail_fwd), і прогін 04.12 упав сегфолтом
    # у libnrt/колективах 2.35 (колективи 2.36 виправляють збої coalesced-операцій). Перевірено на ПК
    # (_tmp/segfault/ccnc): з порогом 0 all_gather лишаються окремими, NEFF без neff_coalesced_ccops/CCGrp.
    # Математика та сама — ті самі all_gather, лише окремими op. Пріоритет — явно заданому значенню середовища.
    if str(env.get("CCNC", os.environ.get("CCNC", "0"))) == "1":
        for k, v in CCNC_ENV.items():
            os.environ.setdefault(k, v)
    return dict(env)


def active_env():
    return {k: os.environ[k] for k in KNOWN_ENV if k in os.environ}


# ---- perf_diag: два набори прапорців в одному процесі (паралельна компіляція в потоках run_jobs)
import threading as _th
from collections.abc import MutableMapping as _MM

_TL = _th.local()


class _ThreadEnv(_MM):
    """os.environ, де для KNOWN_ENV потік може мати власні значення (thread_env). Решта — без змін."""

    def __init__(self, base):
        self._base = base

    def _ov(self, k):
        ov = getattr(_TL, "env", None)
        if ov is not None and k in KNOWN_ENV:
            return ov
        return None

    def __getitem__(self, k):
        ov = self._ov(k)
        if ov is not None:
            return ov[k]
        return self._base[k]

    def __contains__(self, k):
        ov = self._ov(k)
        return (k in ov) if ov is not None else (k in self._base)

    def get(self, k, d=None):
        ov = self._ov(k)
        if ov is not None:
            return ov.get(k, d)
        return self._base.get(k, d)

    def __setitem__(self, k, v):
        self._base[k] = v

    def __delitem__(self, k):
        del self._base[k]

    def __iter__(self):
        return iter(self._base)

    def __len__(self):
        return len(self._base)

    def copy(self):
        return dict(self._base)

    def __getattr__(self, nm):            # putenv/encodekey/… — як у справжнього os.environ
        return getattr(self._base, nm)


def install_thread_env():
    if not isinstance(os.environ, _ThreadEnv):
        os.environ = _ThreadEnv(os.environ)


class thread_env:
    """with thread_env({...}): у цьому потоці KNOWN_ENV = лише ці ключі (потрібен install_thread_env())."""

    def __init__(self, env):
        self.env = None if env is None else {k: str(v) for k, v in env.items()}

    def __enter__(self):
        self.prev = getattr(_TL, "env", None)
        if self.env is not None:
            _TL.env = self.env
        return self

    def __exit__(self, *exc):
        _TL.env = self.prev
        return False
