"""Testes do AQ-10 com chaves de referência independentes da implementação."""

import unittest

import numpy as np

from src.questionnaire import RESPONSE_OPTIONS, questionnaire_for_age, score_responses
from test_application import ITEM_CODES, SYNTHETIC_PROFILES


REFERENCE_OPTIONS = (
    "Concordo totalmente", "Concordo parcialmente", "Discordo parcialmente", "Discordo totalmente",
)
REFERENCE_AGREEMENT = {
    "child": {"A1", "A5", "A7", "A10"},
    "adolescent": {"A1", "A5", "A8", "A10"},
    "adult": {"A1", "A7", "A8", "A10"},
}
PROFILE_VERSIONS = {"Criança": "child", "Adolescente": "adolescent", "Adulto": "adult"}


def reference_responses(profile_name, scores):
    """Escolha respostas sintéticas usando a chave externa ao módulo testado."""
    agreement = REFERENCE_AGREEMENT[PROFILE_VERSIONS[profile_name]]
    return {
        code: REFERENCE_OPTIONS[0] if bool(score) == (code in agreement) else REFERENCE_OPTIONS[3]
        for code, score in zip(ITEM_CODES, scores, strict=True)
    }


class QuestionnaireTests(unittest.TestCase):
    def test_all_120_version_item_response_combinations(self):
        self.assertEqual(RESPONSE_OPTIONS, REFERENCE_OPTIONS)
        for key, age in (("child", 7), ("adolescent", 14), ("adult", 32)):
            version = questionnaire_for_age(age)
            self.assertEqual(version.key, key)
            self.assertEqual(len(version.items), len(ITEM_CODES))
            for code in ITEM_CODES:
                for option in REFERENCE_OPTIONS:
                    with self.subTest(version=key, code=code, option=option):
                        responses = dict.fromkeys(ITEM_CODES, REFERENCE_OPTIONS[0])
                        responses[code] = option
                        actual = score_responses(age, version, responses)
                        expected = int((option in REFERENCE_OPTIONS[:2]) == (code in REFERENCE_AGREEMENT[key]))
                        self.assertEqual(tuple(actual), ITEM_CODES)
                        self.assertEqual(actual[code], expected)

    def test_all_integer_ages_and_under_four_restriction(self):
        for ages, expected in ((range(1, 4), None), (range(4, 12), "child"),
                               (range(12, 17), "adolescent"), (range(17, 65), "adult")):
            for age in ages:
                with self.subTest(age=age):
                    self.assertEqual(getattr(questionnaire_for_age(age), "key", None), expected)

    def test_invalid_ages_and_versions(self):
        for age in (0, -1, 65, 7.0, 7.5, None, float("nan"), float("inf"), "7", True, False, np.bool_(True)):
            with self.subTest(age=age), self.assertRaises(ValueError):
                questionnaire_for_age(age)

        child = questionnaire_for_age(7)
        responses = dict.fromkeys(ITEM_CODES, REFERENCE_OPTIONS[0])
        for age, version in ((1, child), (2, child), (3, child), (14, child), (7, None), (7, "child")):
            with self.subTest(age=age, version=getattr(version, "key", version)), self.assertRaises(ValueError):
                score_responses(age, version, responses)

    def test_invalid_missing_extra_and_incomplete_responses(self):
        child = questionnaire_for_age(7)
        valid = dict.fromkeys(ITEM_CODES, REFERENCE_OPTIONS[0])
        cases = [None, [], {}, dict(valid, A11=REFERENCE_OPTIONS[0])]
        cases.extend({key: value for key, value in valid.items() if key != code} for code in ITEM_CODES)
        cases.extend(dict(valid, A1=bad) for bad in (None, "", "Sim", 1, True, np.nan))
        for responses in cases:
            with self.subTest(responses=responses), self.assertRaises(ValueError):
                score_responses(7, child, responses)

    def test_questionnaire_responses_reproduce_experimental_scores(self):
        for name, profile in SYNTHETIC_PROFILES.items():
            age, _, _, _, scores, *_ = profile
            with self.subTest(profile=name):
                from_questionnaire = score_responses(age, questionnaire_for_age(age), reference_responses(name, scores))
                self.assertEqual(from_questionnaire, dict(zip(ITEM_CODES, scores, strict=True)))
