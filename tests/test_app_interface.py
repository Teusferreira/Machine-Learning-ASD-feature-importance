"""AppTest da interface, com recursos simulados e sem servidor ou artefatos locais."""

import unittest
from unittest.mock import Mock, patch

import app as ui
from src.application import ScreeningModel
from src.application_explainability import ExplainabilityError, IndividualExplanation, ShapContribution
from test_application import INPUT_COLUMNS, ITEM_CODES, SYNTHETIC_PROFILES, synthetic_values
from test_questionnaire import PROFILE_VERSIONS, REFERENCE_OPTIONS

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


def _run_interface():
    """Ponto de entrada do AppTest para a função principal da aplicação."""
    from app import main

    main()


@unittest.skipIf(AppTest is None, "Streamlit AppTest indisponível nesta versão.")
class SimulatedAppInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Mock(classes_=[0, 1])
        self.pipeline.predict.return_value = [1]
        self.pipeline.predict_proba.return_value = [[0.4, 0.6]]
        model = ScreeningModel(self.pipeline, ("f", "m"), ("asian", "unknown", "white european"))
        self.explainer = Mock()
        self.explainer.explain.return_value = IndividualExplanation(
            0.5, 0.6, tuple(ShapContribution(name, 0.1 if name == "A1" else 0.0) for name in INPUT_COLUMNS),
        )
        self.enterContext(patch.object(ui, "_artifact_identity", return_value=("model-fixture", "metadata-fixture")))
        self.enterContext(patch.object(ui, "_load_cached_model", return_value=model))
        self.enterContext(patch.object(ui, "_background_identity", return_value=(100, 42, ("background-fixture",))))
        self.load_explainer = self.enterContext(patch.object(ui, "_load_cached_explainer", return_value=self.explainer))
        self.enterContext(patch.object(ui, "_render_shap_chart"))

    def open_app(self):
        test = AppTest.from_function(_run_interface, default_timeout=10).run()
        self.assertFalse(test.exception)
        return test

    def click_button(self, test, label):
        button = next(button for button in test.button if button.label == label)
        button.click().run()
        self.assertFalse(test.exception)

    def assert_no_result(self, test):
        self.assertFalse(test.exception)
        self.assertFalse(test.metric)
        self.assertNotIn("Resultado do formulário enviado", [heading.value for heading in test.subheader])
        self.assertNotIn("Explicação individual da classificação — SHAP", [heading.value for heading in test.subheader])

    def assert_classification(self, test, predicted_class="SIM", *, yes="60,00%", no="40,00%"):
        metrics = {metric.label: metric.value for metric in test.metric}
        self.assertEqual(metrics.get("Classe prevista"), predicted_class)
        self.assertEqual(
            [bar.proto.text for bar in test.get("progress")],
            [f"Probabilidade estimada de SIM · {yes}", f"Probabilidade estimada de NÃO · {no}"],
        )

    def test_initial_state_and_under_four_questionnaire_restriction(self):
        test = self.open_app()
        self.assert_no_result(test)
        observations = (
            "As classes SIM e NÃO correspondem, respectivamente, aos rótulos originais YES e NO do dataset. "
            "O resultado representa uma classificação experimental de triagem, não um diagnóstico de TEA."
        )
        self.assertTrue(any(observations in paragraph.value for paragraph in test.markdown))
        self.assertIsNone(test.number_input(key="screening_age").value)
        self.assertEqual(test.radio(key="screening_mode").value, "Questionário AQ-10")
        self.assertFalse(test.selectbox)
        test.number_input(key="screening_age").set_value(3).run()
        self.assert_no_result(test)
        self.assertFalse(test.selectbox)
        self.assertFalse(any(button.label == "Classificar" for button in test.button))
        test.radio(key="screening_mode").set_value("Experimental").run()
        self.assert_no_result(test)
        self.assertIsNone(test.selectbox(key="screening_field_experimental_A1").value)
        self.pipeline.predict.assert_not_called()
        self.load_explainer.assert_not_called()

    def test_each_synthetic_example_populates_both_modes_and_waits_for_submit(self):
        for mode in ("Questionário AQ-10", "Experimental"):
            test = self.open_app()
            test.radio(key="screening_mode").set_value(mode).run()
            for name, profile in SYNTHETIC_PROFILES.items():
                with self.subTest(mode=mode, profile=name):
                    calls_before = self.pipeline.predict.call_count
                    self.click_button(test, name)
                    self.assert_no_result(test)
                    self.assertEqual(self.pipeline.predict.call_count, calls_before)
                    self.assertEqual(test.number_input(key="screening_age").value, profile[0])
                    self.assertTrue(any("exemplo sintético" in caption.value for caption in test.caption))

                    version = PROFILE_VERSIONS[name] if mode == "Questionário AQ-10" else "experimental"
                    prefix = f"screening_field_{version}_"
                    for column, expected in zip(("gender", "ethnicity", "jaundice"), profile[1:4], strict=True):
                        self.assertEqual(test.selectbox(key=f"{prefix}{column}").value, expected)
                    items = tuple(test.selectbox(key=f"{prefix}{code}").value for code in ITEM_CODES)
                    if mode == "Experimental":
                        self.assertEqual(items, profile[4])
                    else:
                        self.assertTrue(all(answer in REFERENCE_OPTIONS for answer in items))

                    self.click_button(test, "Classificar")
                    self.assert_classification(test)
                    metrics = {metric.label: metric.value for metric in test.metric}
                    self.assertEqual(metrics["Probabilidade estimada de SIM"], "60,00%")
                    self.assertTrue(any(
                        "**Reconstrução de P(SIM)**" in paragraph.value for paragraph in test.markdown
                    ))
                    self.assertEqual(self.pipeline.predict.call_count, calls_before + 1)
                    actual_frame = self.pipeline.predict.call_args.args[0]
                    self.assertEqual(actual_frame.iloc[0].to_dict(), synthetic_values(profile))
                    self.assertEqual(self.explainer.explain.call_args.args[0], synthetic_values(profile))

    def test_incomplete_forms_do_not_call_the_pipeline(self):
        for mode in ("Questionário AQ-10", "Experimental"):
            with self.subTest(mode=mode):
                test = self.open_app()
                test.radio(key="screening_mode").set_value(mode).run()
                test.number_input(key="screening_age").set_value(7).run()
                self.click_button(test, "Classificar")
                self.assert_no_result(test)
                self.assertTrue(any("Preencha todos os campos" in error.value for error in test.error))
        self.pipeline.predict.assert_not_called()
        self.load_explainer.assert_not_called()

    def test_clear_removes_fields_and_previous_results(self):
        test = self.open_app()
        self.click_button(test, "Adulto")
        self.click_button(test, "Classificar")
        self.assert_classification(test)
        self.click_button(test, "Limpar formulário")
        self.assert_no_result(test)
        self.assertIsNone(test.number_input(key="screening_age").value)
        self.assertFalse(test.selectbox)
        self.assertFalse(any("exemplo sintético" in caption.value for caption in test.caption))
        test.number_input(key="screening_age").set_value(32).run()
        self.assert_no_result(test)
        self.assertEqual(len(test.selectbox), 13)
        self.assertTrue(all(field.value is None for field in test.selectbox))
        self.pipeline.predict.assert_called_once()

    def test_results_disappear_when_age_or_mode_changes(self):
        test = self.open_app()
        self.click_button(test, "Adulto")
        self.click_button(test, "Classificar")
        self.assert_classification(test)
        test.number_input(key="screening_age").set_value(33).run()
        self.assert_no_result(test)
        self.pipeline.predict.assert_called_once()

        self.click_button(test, "Adulto")
        self.click_button(test, "Classificar")
        self.assert_classification(test)
        test.radio(key="screening_mode").set_value("Experimental").run()
        self.assert_no_result(test)
        self.assertEqual(self.pipeline.predict.call_count, 2)
        self.assertTrue(all(field.value is None for field in test.selectbox))

    def test_answers_are_not_reused_when_switching_questionnaire_versions(self):
        test = self.open_app()
        self.click_button(test, "Criança")
        self.assertIsNotNone(test.selectbox(key="screening_field_child_A1").value)
        for age, version in ((14, "adolescent"), (32, "adult"), (7, "child")):
            with self.subTest(age=age):
                test.number_input(key="screening_age").set_value(age).run()
                self.assert_no_result(test)
                for code in ITEM_CODES:
                    self.assertIsNone(test.selectbox(key=f"screening_field_{version}_{code}").value)
        self.pipeline.predict.assert_not_called()

    def test_classification_is_preserved_if_shap_is_unavailable(self):
        self.pipeline.predict.return_value = [0]
        self.pipeline.predict_proba.return_value = [[0.6, 0.4]]
        self.load_explainer.side_effect = ExplainabilityError("falha simulada")
        test = self.open_app()
        self.click_button(test, "Adulto")
        self.click_button(test, "Classificar")
        self.assert_classification(test, "NÃO", yes="40,00%", no="60,00%")
        self.assertEqual(len(test.metric), 1)
        self.assertTrue(any("explicação individual está indisponível" in notice.value for notice in test.warning))
        self.assertFalse(any("falha simulada" in notice.value for notice in test.warning))
        self.explainer.explain.assert_not_called()
