from crossmap.annotation.agreement import krippendorff_alpha_nominal

N = None
# Exemplo de referência de Krippendorff (Computing Krippendorff's Alpha-Reliability, 2011):
# 4 codificadores, 12 unidades, dados faltantes; alfa nominal publicado = 0,743.
CODERS = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, N, N, N],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, N, 3],
    [N, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, N],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, N],
]


def test_reference_example():
    units = [list(col) for col in zip(*CODERS)]
    assert abs(krippendorff_alpha_nominal(units) - 0.743) < 0.001


def test_perfect_agreement_is_one():
    assert krippendorff_alpha_nominal([["a", "a"], ["b", "b"], ["c", "c"]]) == 1.0


def test_systematic_disagreement_is_negative():
    assert krippendorff_alpha_nominal([["a", "b"], ["b", "a"], ["a", "b"], ["b", "a"]]) < 0


def test_units_with_single_label_ignored():
    base = [["a", "a"], ["b", "b"], ["a", "b"]]
    assert krippendorff_alpha_nominal(base) == krippendorff_alpha_nominal(base + [["a", None, None]])
