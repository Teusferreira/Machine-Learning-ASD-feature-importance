"""Preprocessadores reutilizáveis para os modelos do protocolo experimental."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


QUESTION_COLUMNS = tuple(f"A{number}" for number in range(1, 11))
PREDICTOR_COLUMNS = (*QUESTION_COLUMNS, "Age", "gender", "ethnicity", "jaundice")


def normalize_ethnicity(values):
    """Unifica o marcador original e valores nulos na categoria unknown."""
    return values.replace("?", "unknown").fillna("unknown")


def encode_jaundice(values):
    """Converte o domínio validado no/yes em 0/1."""
    encoded = values["jaundice"].map({"no": 0, "yes": 1})
    if encoded.isna().any():
        raise ValueError("jaundice deve conter apenas no ou yes.")
    return encoded.astype("int8").to_frame()


def build_preprocessor(*, scale_age):
    """Retorna um pipeline sem ajuste, com nomes de atributos na saída."""
    ethnicity = Pipeline([
        ("normalize", FunctionTransformer(
            normalize_ethnicity, feature_names_out="one-to-one"
        )),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("questions", "passthrough", list(QUESTION_COLUMNS)),
        ("age", StandardScaler() if scale_age else "passthrough", ["Age"]),
        ("gender", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["gender"]),
        ("ethnicity", ethnicity, ["ethnicity"]),
        ("jaundice", FunctionTransformer(
            encode_jaundice, feature_names_out="one-to-one"
        ), ["jaundice"]),
    ])
    return Pipeline([("preprocessing", columns)]).set_output(transform="pandas")
