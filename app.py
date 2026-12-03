"""Interface Streamlit para a demonstração acadêmica do modelo de triagem."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from hashlib import file_digest
from math import fsum
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st

from src.application import (
    ArtifactError,
    InferenceError,
    ScreeningModel,
    ScreeningPrediction,
    load_model,
    predict,
)
from src.model_evaluation import RANDOM_STATE, SOURCES
from src.preprocessing import QUESTION_COLUMNS
from src.questionnaire import RESPONSE_OPTIONS, Questionnaire, questionnaire_for_age, score_responses

if TYPE_CHECKING:
    from src.application_explainability import IndividualExplanation, ScreeningExplainer


_TITLE = "ASD Screening — Machine Learning"
_SHAP_TITLE = "Explicação individual da classificação — SHAP"
_PROJECT_ROOT = Path(__file__).resolve().parent
_MODEL_DIR = _PROJECT_ROOT / "models"
_ARTIFACT_FILES = ("random_forest_pipeline.joblib", "model_metadata.json")
_BACKGROUND_SIZE = 100
_ATTRIBUTE_LABELS = {"Age": "Idade", "gender": "Gênero", "ethnicity": "Etnia", "jaundice": "Icterícia"}
_GENDER_LABELS = {"f": "Feminino", "m": "Masculino"}
_CLASS_LABELS = {"YES": "SIM", "NO": "NÃO"}
_ETHNICITY_LABELS = {
    "latino": "Latina",
    "white european": "Branca europeia",
    "black": "Negra",
    "asian": "Asiática",
    "hispanic": "Hispânica",
    "south asian": "Do Sul da Ásia",
    "middle eastern": "Do Oriente Médio",
    "mixed": "Mista",
    "turkish": "Turca",
    "pasifika": "Pasifika",
    "native indian": "Native Indian",
    "unknown": "Desconhecida",
    "others": "Outra",
}
_JAUNDICE_LABELS = {"yes": "Sim", "no": "Não"}
_QUESTIONNAIRE_MODE = "Questionário AQ-10"
_MODE_KEY = "screening_mode"
_AGE_KEY = "screening_age"
_FIELD_PREFIX = "screening_field_"
_EXAMPLE_KEY = "screening_synthetic_example"
_SYNTHETIC_EXAMPLES = {
    "Criança": (7, "f", "asian", "no", (1, 0, 1, 0, 1, 0, 1, 0, 1, 0)),
    "Adolescente": (14, "m", "unknown", "yes", (0, 0, 1, 0, 0, 1, 0, 0, 1, 0)),
    "Adulto": (32, "m", "white european", "no", (1, 1, 0, 1, 1, 0, 1, 1, 0, 1)),
}


def _file_hashes(paths: Iterable[Path]) -> tuple[str, ...]:
    """Calcule os SHA-256 dos arquivos na ordem usada pelas chaves do cache."""
    hashes = []
    for path in paths:
        with path.open("rb") as source:
            hashes.append(file_digest(source, "sha256").hexdigest())
    return tuple(hashes)


def _artifact_identity() -> tuple[str, ...]:
    """Identifique o par de artefatos do modelo pelo conteúdo."""
    return _file_hashes(_MODEL_DIR / filename for filename in _ARTIFACT_FILES)


def _background_identity() -> tuple[int, int, tuple[str, ...]]:
    """Identifique a amostra determinística a partir dos arquivos de origem e da seleção."""
    data = _PROJECT_ROOT / "data"
    paths = (
        data / "processed" / "experimental_partitions.csv",
        data / "processed" / "experimental_partitions_metadata.json",
        *(data / "raw" / filename for filename, _, _ in SOURCES),
    )
    return _BACKGROUND_SIZE, RANDOM_STATE, _file_hashes(paths)


@st.cache_resource(show_spinner="Carregando o modelo de triagem…")
def _load_cached_model(artifact_hashes: tuple[str, ...]) -> ScreeningModel:
    """Reutilize o modelo carregado para a combinação de hashes recebida."""
    return load_model()


@st.cache_resource(scope="session", max_entries=1, show_spinner=False)
def _load_cached_explainer(
    _model: ScreeningModel,
    artifact_hashes: tuple[str, ...],
    background_identity: tuple[int, int, tuple[str, ...]],
) -> ScreeningExplainer:
    """Reutilize o explicador na sessão com o mesmo modelo e background."""
    from src.application_explainability import ScreeningExplainer

    return ScreeningExplainer(_model)


def _form_field_prefix(version: Questionnaire | None) -> str:
    """Separe o estado dos campos por versão e modo."""
    return f"{_FIELD_PREFIX}{version.key if version else 'experimental'}_"


def _forget_example() -> None:
    """Remova a identificação do exemplo ao mudar idade ou modo manualmente."""
    st.session_state.pop(_EXAMPLE_KEY, None)


def _clear_form() -> None:
    """Esvazie idade e campos antes que os widgets sejam recriados."""
    st.session_state[_AGE_KEY] = None
    for key in tuple(st.session_state):
        if key.startswith(_FIELD_PREFIX):
            st.session_state[key] = None
    _forget_example()


def _load_example(name: str) -> None:
    """Preencha um exemplo sintético no modo atual, sem submetê-lo."""
    age, gender, ethnicity, jaundice, bits = _SYNTHETIC_EXAMPLES[name]
    version = questionnaire_for_age(age) if st.session_state[_MODE_KEY] == _QUESTIONNAIRE_MODE else None
    answers: dict[str, int | str] = dict(zip(QUESTION_COLUMNS, bits, strict=True))
    if version is not None:
        agree, disagree = RESPONSE_OPTIONS[1], RESPONSE_OPTIONS[2]
        agreement_scores = score_responses(age, version, dict.fromkeys(QUESTION_COLUMNS, agree))
        answers = {
            code: agree if score == agreement_scores[code] else disagree
            for code, score in answers.items()
        }

    _clear_form()
    st.session_state[_AGE_KEY] = age
    st.session_state[_EXAMPLE_KEY] = name
    fields = {"gender": gender, "ethnicity": ethnicity, "jaundice": jaundice, **answers}
    prefix = _form_field_prefix(version)
    for field, value in fields.items():
        st.session_state[f"{prefix}{field}"] = value


def _render_form(
    model: ScreeningModel, age: int, version: Questionnaire | None,
) -> tuple[bool, dict[str, object], dict[str, object]]:
    """Recolha os dados gerais e as respostas da versão ou do modo experimental."""
    form_key = version.key if version else "experimental"
    prefix = _form_field_prefix(version)
    ethnicity_options = tuple(value for value in _ETHNICITY_LABELS if value in model.ethnicity_values)
    with st.form(f"screening_form_{form_key}", enter_to_submit=False):
        st.subheader("Dados gerais")
        left, right = st.columns(2)
        with left:
            gender = st.selectbox(
                "Gênero", model.gender_values, index=None, placeholder="Selecione o gênero",
                format_func=_GENDER_LABELS.__getitem__, key=f"{prefix}gender",
            )
            ethnicity = st.selectbox(
                "Etnia", ethnicity_options, index=None, placeholder="Selecione a etnia",
                format_func=_ETHNICITY_LABELS.__getitem__, key=f"{prefix}ethnicity",
            )
        with right:
            jaundice = st.selectbox(
                "Histórico de icterícia", tuple(_JAUNDICE_LABELS), index=None,
                placeholder="Selecione Sim ou Não", format_func=_JAUNDICE_LABELS.__getitem__,
                key=f"{prefix}jaundice",
            )

        responses = _render_items(prefix, version)
        submitted = st.form_submit_button("Classificar", type="primary")

    return submitted, {"Age": age, "gender": gender, "ethnicity": ethnicity, "jaundice": jaundice}, responses


def _render_items(prefix: str, version: Questionnaire | None) -> dict[str, object]:
    """Apresente os itens AQ-10 ou os seletores de escores diretos."""
    if version is not None:
        st.subheader(version.title)
        if version.for_caregiver:
            st.caption("O questionário deve ser preenchido pelo responsável.")
        st.caption(
            "Adaptação educacional baseada nos itens e nas regras de Allison, Auyeung e Baron-Cohen (2012), "
            f"Autism Research Centre, University of Cambridge. [Instrumento original]({version.source})"
        )
        return {
            code: st.selectbox(
                f"{code} — {item}", RESPONSE_OPTIONS, index=None,
                placeholder="Selecione a resposta", key=f"{prefix}{code}",
            )
            for code, item in zip(QUESTION_COLUMNS, version.items, strict=True)
        }

    st.subheader("Itens de triagem")
    st.caption(
        "Selecione o escore de cada item de A1 a A10. Os valores 0 e 1 são escores "
        "previamente codificados no dataset. O significado de cada código depende "
        "da regra de pontuação do item."
    )
    first, second = st.columns(2)
    scores = {}
    for column, items in ((first, QUESTION_COLUMNS[:5]), (second, QUESTION_COLUMNS[5:])):
        with column:
            for code in items:
                scores[code] = st.selectbox(
                    code, (0, 1), index=None, placeholder="Selecione o escore", key=f"{prefix}{code}",
                )
    return scores


def _render_result(result: ScreeningPrediction) -> None:
    """Mostre a classe e as duas probabilidades do envio concluído."""
    st.subheader("Resultado do formulário enviado")
    st.caption("Alterações nos campos só entram no cálculo após um novo envio.")
    st.metric("Classe prevista", _CLASS_LABELS[result.predicted_class])
    for label, probability in (("YES", result.probability_yes), ("NO", result.probability_no)):
        percentage = f"{probability:.2%}".replace(".", ",")
        st.progress(probability, text=f"Probabilidade estimada de {_CLASS_LABELS[label]} · {percentage}")
    st.caption(
        "As probabilidades estimam as classes SIM e NÃO. "
        "Elas não são probabilidades clínicas calibradas de autismo."
    )


def _render_shap_chart(explanation: IndividualExplanation) -> None:
    """Mostre as contribuições em pontos percentuais com uma paleta própria."""
    import altair as alt

    down, up = "Diminui P(SIM)", "Aumenta P(SIM)"
    text_color = "#172033"
    line_color = "#526177"
    rows = []
    extent = 1.0
    for contribution in explanation.contributions:
        points = 100 * contribution.value
        extent = max(extent, abs(points))
        signed = f"{points:+.2f}" if points else "0.00"
        rows.append({
            "attribute": _ATTRIBUTE_LABELS.get(contribution.attribute, contribution.attribute),
            "points": points,
            "signed": signed.replace(".", ","),
            "direction": down if points < 0 else up,
        })

    x = alt.X(
        "points:Q", title="Contribuição (p.p.)",
        scale=alt.Scale(domain=[-extent, extent], padding=68, nice=False),
        axis=alt.Axis(grid=False, tickCount=5),
    )
    y = alt.Y(
        "attribute:N", sort=[row["attribute"] for row in rows], title=None,
        axis=alt.Axis(labelFontSize=12),
    )
    chart = alt.Chart(alt.InlineData(values=rows)).encode(x=x, y=y)
    bars = chart.mark_bar(size=15).encode(
        color=alt.Color(
            "direction:N", title=None,
            scale=alt.Scale(domain=[down, up], range=["#3275bf", "#d64646"]),
            legend=alt.Legend(orient="bottom", direction="vertical"),
        ),
        tooltip=[
            alt.Tooltip("attribute:N", title="Atributo"),
            alt.Tooltip("signed:N", title="Contribuição (p.p.)"),
        ],
    )
    zero = alt.Chart(alt.InlineData(values=[{"points": 0}])).mark_rule(
        color=line_color, strokeWidth=1.2,
    ).encode(x=x)
    label_style = {"color": text_color, "fontSize": 13, "fontWeight": "bold"}
    negative_labels = chart.transform_filter("datum.points < 0").mark_text(
        align="right", dx=-5, **label_style,
    ).encode(text="signed:N")
    positive_labels = chart.transform_filter("datum.points >= 0").mark_text(
        align="left", dx=5, **label_style,
    ).encode(text="signed:N")
    chart = (
        alt.layer(bars, zero, negative_labels, positive_labels)
        .properties(
            height=alt.Step(25), background="#f8fafc",
            padding={"left": 12, "right": 12, "top": 12, "bottom": 12},
        )
        .configure_axis(labelColor=text_color, titleColor=text_color, domainColor=line_color, tickColor=line_color)
        .configure_legend(labelColor=text_color, titleColor=text_color)
        .configure_view(stroke=None)
    )
    st.altair_chart(
        chart, width="stretch", theme=None,
        alt="Contribuições SHAP para P(SIM), em pontos percentuais, ordenadas por magnitude absoluta.",
    )


def _render_probability_reconstruction(explanation: IndividualExplanation) -> None:
    """Mostre como a referência e as contribuições reconstroem P(SIM)."""
    contributions = tuple(item.value for item in explanation.contributions)
    positive = fsum(value for value in contributions if value > 0)
    negative = fsum(value for value in contributions if value < 0)
    reconstructed = fsum((explanation.base_value, *contributions))

    reference_text = f"{explanation.base_value:.4%}".replace(".", ",")
    positive_text = f"{100 * positive:+.4f}".replace(".", ",")
    negative_text = f"{100 * negative:+.4f}".replace(".", ",")
    reconstructed_text = f"{reconstructed:.4%}".replace(".", ",")
    predicted_text = f"{explanation.probability_yes:.4%}".replace(".", ",")

    st.markdown(
        "**Reconstrução de P(SIM)**\n\n"
        f"{reference_text} (referência) + ({positive_text} p.p.) (positivas) "
        f"+ ({negative_text} p.p.) (negativas) = **{reconstructed_text}**. "
        f"O modelo estimou **{predicted_text}**."
    )
    st.caption(
        "As contribuições são variações em pontos percentuais em relação à referência e não precisam somar 100%. "
        "Pequenas diferenças ao somar os números exibidos podem decorrer do arredondamento da apresentação."
    )


def _render_explanation(
    model: ScreeningModel, artifact_hashes: tuple[str, ...], values: Mapping[str, object],
) -> IndividualExplanation | None:
    """Explique somente a classificação concluída no envio atual."""
    st.subheader(_SHAP_TITLE)
    content = st.empty()
    try:
        with content.container():
            with st.spinner("Calculando a explicação individual…"):
                explainer = _load_cached_explainer(model, artifact_hashes, _background_identity())
                explanation = explainer.explain(values)

            reference, predicted = st.columns(2)
            reference.metric(
                "Probabilidade de referência", f"{explanation.base_value:.2%}".replace(".", ","),
            )
            predicted.metric(
                "Probabilidade estimada de SIM", f"{explanation.probability_yes:.2%}".replace(".", ","),
            )
            _render_shap_chart(explanation)
            _render_probability_reconstruction(explanation)
    except Exception:
        content.warning(
            "A explicação individual está indisponível. "
            "A classificação e as probabilidades continuam exibidas acima."
        )
        return None

    st.caption(
        f"O SHAP usa uma amostra de referência de {_BACKGROUND_SIZE} "
        f"registros exclusivamente do conjunto de desenvolvimento (random_state={RANDOM_STATE}). "
        "Contribuições positivas aumentam a probabilidade estimada de SIM e negativas a diminuem."
    )
    st.caption(
        "As contribuições das variáveis transformadas foram somadas por atributo para exibir "
        "os 14 atributos originais. O SHAP explica o comportamento do modelo e não identifica "
        "causas clínicas do TEA."
    )
    return explanation


def _render_questionnaire_scores(
    version: Questionnaire, scores: Mapping[str, object], explanation: IndividualExplanation | None,
) -> None:
    """Relacione os itens enviados aos escores e às contribuições disponíveis."""
    contributions = {} if explanation is None else {
        contribution.attribute: contribution.value for contribution in explanation.contributions
    }
    rows = []
    for code, item in zip(QUESTION_COLUMNS, version.items, strict=True):
        row = {"Código": code, "Item": item, "Escore binário": scores[code]}
        if code in contributions:
            row["SHAP (p.p.)"] = f"{100 * contributions[code]:+.2f}".replace(".", ",")
        rows.append(row)
    with st.expander("Escores binários dos itens enviados"):
        st.table(rows, hide_index=True, border="horizontal")


def _render_model_info() -> None:
    """Apresente o contexto do trabalho e os limites da interpretação."""
    with st.expander("Sobre o modelo e suas limitações"):
        st.markdown(
            "Esta demonstração tem finalidade exclusivamente acadêmica. Ela ilustra o uso "
            "de um modelo **Random Forest** de classificação supervisionada, treinado no "
            "conjunto de desenvolvimento do **ASD Screening V3**.\n\n"
            "As classes SIM e NÃO correspondem, respectivamente, aos rótulos originais YES e NO do dataset. "
            "O resultado representa uma classificação experimental de triagem, não um diagnóstico de TEA.\n\n"
            "A origem desses rótulos e a equivalência dos itens entre faixas etárias ainda precisam "
            "ser verificadas. As relações aprendidas pelo modelo podem refletir a composição "
            "da amostra e vieses demográficos. O modelo não passou por validação clínica "
            "externa. As probabilidades do modelo não são probabilidades clínicas calibradas "
            "de autismo, e o protótipo não substitui avaliação profissional.\n\n"
            "O modo questionário é uma adaptação educacional baseada nas regras oficiais do AQ-10. "
            "A correspondência entre os instrumentos originais e todos os registros da V3 ainda "
            "não foi integralmente confirmada. O modelo foi desenvolvido com os escores binários "
            "fornecidos pelo dataset, incluindo registros de 1 a 3 anos. Como o instrumento usado "
            "nesses registros ainda não foi confirmado, essa faixa está disponível apenas no modo experimental.\n\n"
            "A versão adolescente cobre 12 a 16 anos neste protótipo, conforme documentado no ASDTests. "
            "O formulário original de Cambridge indica 12 a 15 anos. "
            "[Documentação do ASDTests](https://pmc.ncbi.nlm.nih.gov/articles/PMC6545188/)\n\n"
            "O Autism Research Centre disponibiliza o AQ-10 para uso sem fins lucrativos, incluindo "
            "pesquisa e educação. As condições de redistribuição pública destas adaptações permanecem "
            "por confirmar. [Referência científica](https://doi.org/10.1016/j.jaac.2011.11.003)"
        )


def main() -> None:
    """Renderize a demonstração e execute inferência após o envio do formulário."""
    st.set_page_config(page_title=_TITLE, layout="centered")
    st.title(_TITLE)
    st.write(
        "Demonstração acadêmica de aprendizado de máquina para a classificação de "
        "rótulos de triagem do Transtorno do Espectro Autista (TEA)."
    )
    st.warning("Esta ferramenta não constitui um instrumento de diagnóstico clínico.")

    try:
        artifact_hashes = _artifact_identity()
        model = _load_cached_model(artifact_hashes)
    except (OSError, ArtifactError):
        st.error(
            "O modelo aprovado está indisponível. Confira se os artefatos estão completos "
            "e se a aplicação foi iniciada no ambiente do projeto."
        )
    else:
        _render_screening(model, artifact_hashes)

    _render_model_info()


def _render_screening(model: ScreeningModel, artifact_hashes: tuple[str, ...]) -> None:
    """Componha o formulário da idade atual e processe apenas o envio explícito."""
    mode = st.radio(
        "Modo de entrada", (_QUESTIONNAIRE_MODE, "Experimental"), horizontal=True,
        key=_MODE_KEY, on_change=_forget_example,
    )
    with st.expander("Exemplos sintéticos"):
        st.caption(
            "Os exemplos preenchem o formulário para demonstração acadêmica. "
            "Para obter um resultado, use Classificar."
        )
        for column, name in zip(st.columns(len(_SYNTHETIC_EXAMPLES)), _SYNTHETIC_EXAMPLES, strict=True):
            column.button(name, key=f"load_example_{name}", on_click=_load_example, args=(name,))
    st.button("Limpar formulário", on_click=_clear_form)

    age = st.number_input(
        "Idade em anos", min_value=1, max_value=64, value=None, step=1,
        placeholder="De 1 a 64 anos", key=_AGE_KEY, on_change=_forget_example,
    )
    if example := st.session_state.get(_EXAMPLE_KEY):
        st.caption(f"Formulário preenchido a partir do exemplo sintético **{example}**.")
    if age is None:
        st.info("Informe a idade para abrir o formulário.")
        return

    version = questionnaire_for_age(age) if mode == _QUESTIONNAIRE_MODE else None
    if mode == _QUESTIONNAIRE_MODE and version is None:
        st.info("Para idades de 1 a 3 anos, selecione o modo Experimental.")
        return

    submitted, general, responses = _render_form(model, age, version)
    if not submitted:
        return

    try:
        scores = score_responses(age, version, responses) if version else responses
        values = {**scores, **general}
        result = predict(model, values)
    except ValueError:
        st.error("Preencha todos os campos e selecione uma opção para cada item antes de enviar.")
    except InferenceError:
        st.error("Não foi possível calcular a previsão. Tente enviar o formulário novamente.")
    else:
        _render_result(result)
        explanation = _render_explanation(model, artifact_hashes, values)
        if version is not None:
            _render_questionnaire_scores(version, scores, explanation)


if __name__ == "__main__":
    main()
