"""Adaptações educacionais dos itens AQ-10 de Allison, Auyeung e Baron-Cohen.

Fontes dos itens e das chaves: Autism Research Centre, University of Cambridge.
Referência científica: doi:10.1016/j.jaac.2011.11.003.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral


RESPONSE_OPTIONS = (
    "Concordo totalmente",
    "Concordo parcialmente",
    "Discordo parcialmente",
    "Discordo totalmente",
)


@dataclass(frozen=True)
class Questionnaire:
    """Identificação, textos ordenados e chave de concordância de uma versão."""

    key: str
    title: str
    source: str
    for_caregiver: bool
    items: tuple[str, ...]
    agreement_items: frozenset[int]


CHILD = Questionnaire(
    "child", "AQ-10 Infantil", "https://docs.autismresearchcentre.com/tests/AQ10-Child.pdf", True,
    (
        "A criança costuma perceber sons discretos que passam despercebidos às outras pessoas.",
        "A criança costuma prestar mais atenção ao conjunto do que aos pequenos detalhes.",
        "Em grupo, a criança acompanha com facilidade conversas de várias pessoas ao mesmo tempo.",
        "A criança consegue alternar com facilidade entre atividades diferentes.",
        "A criança não sabe como dar continuidade a uma conversa com colegas.",
        "A criança se sai bem em conversas informais.",
        "Quando alguém lê uma história para a criança, ela tem dificuldade de perceber o que os personagens pretendem ou sentem.",
        "Na pré-escola, a criança gostava de brincar de faz de conta com outras crianças.",
        "Para a criança, é fácil perceber o que alguém pensa ou sente apenas olhando para seu rosto.",
        "A criança tem dificuldade para fazer novas amizades.",
    ),
    frozenset({1, 5, 7, 10}),
)

ADOLESCENT = Questionnaire(
    "adolescent", "AQ-10 Adolescente", "https://docs.autismresearchcentre.com/tests/AQ10-Adolescent.pdf", True,
    (
        "O adolescente percebe padrões nas coisas o tempo todo.",
        "O adolescente costuma prestar mais atenção ao conjunto do que aos pequenos detalhes.",
        "Em grupo, o adolescente acompanha com facilidade conversas de várias pessoas ao mesmo tempo.",
        "Depois de uma interrupção, o adolescente consegue retomar rapidamente o que estava fazendo.",
        "Com frequência, o adolescente não sabe como dar continuidade a uma conversa.",
        "O adolescente se sai bem em conversas informais.",
        "Quando era mais novo, o adolescente gostava de brincar de faz de conta com outras crianças.",
        "O adolescente tem dificuldade de imaginar como seria ser outra pessoa.",
        "Para o adolescente, lidar com situações sociais é fácil.",
        "O adolescente tem dificuldade para fazer novas amizades.",
    ),
    frozenset({1, 5, 8, 10}),
)

ADULT = Questionnaire(
    "adult", "AQ-10 Adulto", "https://docs.autismresearchcentre.com/tests/AQ10.pdf", False,
    (
        "Costumo perceber sons discretos que passam despercebidos às outras pessoas.",
        "Geralmente presto mais atenção ao conjunto do que aos pequenos detalhes.",
        "Consigo fazer mais de uma coisa ao mesmo tempo com facilidade.",
        "Se houver uma interrupção, consigo retomar rapidamente o que estava fazendo.",
        "Percebo com facilidade o que fica implícito quando alguém fala comigo.",
        "Sei perceber quando alguém que me ouve está ficando entediado.",
        "Ao ler uma história, tenho dificuldade para entender as intenções dos personagens.",
        "Gosto de reunir informações sobre categorias, como tipos de carros, aves, trens ou plantas.",
        "É fácil para mim perceber o que alguém pensa ou sente apenas olhando para seu rosto.",
        "Tenho dificuldade para entender as intenções das pessoas.",
    ),
    frozenset({1, 7, 8, 10}),
)


def questionnaire_for_age(age: object) -> Questionnaire | None:
    """Selecione a versão do protótipo ou retorne None para idades de 1 a 3."""
    if isinstance(age, bool) or not isinstance(age, Integral) or not 1 <= age <= 64:
        raise ValueError("Informe uma idade inteira entre 1 e 64 anos.")
    if age <= 3:
        return None
    if age <= 11:
        return CHILD
    # O ASDTests documenta 12–16 anos, enquanto o PDF de Cambridge indica 12–15.
    if age <= 16:
        return ADOLESCENT
    return ADULT


def score_responses(
    age: object, version: Questionnaire, responses: Mapping[str, object],
) -> dict[str, int]:
    """Valide idade, versão e respostas e produza os dez escores do pipeline."""
    expected = questionnaire_for_age(age)
    if expected is None or version != expected:
        raise ValueError("A versão do questionário não corresponde à idade informada.")
    codes = tuple(f"A{number}" for number in range(1, len(expected.items) + 1))
    if not isinstance(responses, Mapping) or set(responses) != set(codes):
        raise ValueError("Informe exatamente as respostas de A1 a A10.")

    scores = {}
    for number, code in enumerate(codes, start=1):
        response = responses[code]
        if not isinstance(response, str) or response not in RESPONSE_OPTIONS:
            raise ValueError(f"Selecione uma das quatro opções de resposta para {code}.")
        agrees = response in RESPONSE_OPTIONS[:2]
        scores[code] = int(agrees == (number in expected.agreement_items))
    return scores
