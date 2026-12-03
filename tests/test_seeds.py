"""Seeds are functions of names: fixed values, so that released results stay reproducible."""
import hashlib

from nwyt import seeds


def test_policy_seed_is_the_first_48_bits_of_sha256():
    key = seeds.init_key("fixed", 3)
    assert key == "('fixed', 3)"
    want = int(hashlib.sha256(("base|%s|40" % key).encode()).hexdigest()[:12], 16)
    assert seeds.policy_seed("base", key, 40) == want
    assert seeds.policy_seed("base", key, 40) < 2 ** 48


def test_same_salt_same_noise_other_salt_other_noise():
    key = seeds.init_key("fixed", 0)
    assert seeds.policy_seed(seeds.BASE_SALT, key, 8) == seeds.policy_seed(seeds.BASE_SALT, key, 8)
    assert seeds.policy_seed(seeds.BASE_SALT, key, 8) != seeds.policy_seed(seeds.RESAMPLE_SALT, key, 8)
    assert seeds.policy_seed(seeds.BASE_SALT, key, 8) != seeds.policy_seed(seeds.BASE_SALT, key, 16)


def test_env_seed_and_keyed_rng():
    assert seeds.env_seed("fixed", 6, 12) == 106012
    assert seeds.env_seed("fresh", 6, 12) == 906012
    a = seeds.keyed_rng("oft", 0, 5).integers(0, 1000, 5)
    b = seeds.keyed_rng("oft", 0, 5).integers(0, 1000, 5)
    assert list(a) == list(b)
