"""Diagnosis-1-first dermatology taxonomy mapping for ISIC Archive metadata."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel


class DiagnosisClass(StrEnum):
    """11-class fine dermatology taxonomy."""

    MELANOMA = "melanoma"
    BASAL_CELL_CARCINOMA = "basal_cell_carcinoma"
    SQUAMOUS_CELL_CARCINOMA = "squamous_cell_carcinoma"
    ACTINIC_KERATOSIS_OR_IEC = "actinic_keratosis_or_iec"
    NEVUS = "nevus"
    BENIGN_KERATOSIS = "benign_keratosis"
    DERMATOFIBROMA = "dermatofibroma"
    VASCULAR = "vascular"
    BENIGN_ADNEXAL_OR_OTHER = "benign_adnexal_or_other"
    OTHER_MALIGNANT = "other_malignant"
    INDETERMINATE = "indeterminate"


class TaxonomyMapping(BaseModel):
    """Normalized diagnostic target and mimic flags."""

    fine_class: DiagnosisClass
    binary_malignant: bool | None
    is_melanoma: bool
    is_hard_benign_mimic: bool


_KERATOSIS_KEYWORDS = (
    "seborrheic keratosis",
    "solar lentigo",
    "lentigo",
    "lichen planus",
    "verruca",
    "flat melanotic",
)

_VASCULAR_KEYWORDS = (
    "vascular",
    "hemangioma",
    "angiokeratoma",
    "lymphangioma",
    "angioma",
)

_ACTINIC_KEYWORDS = (
    "actinic",
    "bowen",
    "intraepithelial",
    "atypical melanocytic",
)


def map_isic_taxonomy(
    diagnosis_1: str | None,
    diagnosis_2: str | None = None,
    diagnosis_3: str | None = None,
    diagnosis_4: str | None = None,
    confirm_type: str | None = None,
) -> TaxonomyMapping:
    """Map ISIC diagnostic hierarchy checking diagnosis_1 FIRST to prevent label leakage."""
    d1 = (diagnosis_1 or "").strip().lower()
    d2 = (diagnosis_2 or "").strip().lower()
    d3 = (diagnosis_3 or "").strip().lower()
    d4 = (diagnosis_4 or "").strip().lower()
    d234 = f"{d2} {d3} {d4}"
    d34 = f"{d3} {d4}"
    is_histopath = (confirm_type or "").strip().lower() == "histopathology"

    if d1 == "indeterminate" or (d1 == "" and any(kw in d34 for kw in _ACTINIC_KEYWORDS)):
        fine = (
            DiagnosisClass.ACTINIC_KERATOSIS_OR_IEC
            if any(kw in d234 for kw in _ACTINIC_KEYWORDS)
            else DiagnosisClass.INDETERMINATE
        )
        return TaxonomyMapping(
            fine_class=fine,
            binary_malignant=None,
            is_melanoma=False,
            is_hard_benign_mimic=False,
        )

    if d1 == "malignant":
        if "melanoma" in d234:
            return TaxonomyMapping(
                fine_class=DiagnosisClass.MELANOMA,
                binary_malignant=True,
                is_melanoma=True,
                is_hard_benign_mimic=False,
            )
        if "basal cell" in d34 or "adnexal epithelial" in d2:
            return TaxonomyMapping(
                fine_class=DiagnosisClass.BASAL_CELL_CARCINOMA,
                binary_malignant=True,
                is_melanoma=False,
                is_hard_benign_mimic=False,
            )
        if "squamous cell" in d34 or "epidermal" in d2:
            return TaxonomyMapping(
                fine_class=DiagnosisClass.SQUAMOUS_CELL_CARCINOMA,
                binary_malignant=True,
                is_melanoma=False,
                is_hard_benign_mimic=False,
            )
        return TaxonomyMapping(
            fine_class=DiagnosisClass.OTHER_MALIGNANT,
            binary_malignant=True,
            is_melanoma=False,
            is_hard_benign_mimic=False,
        )

    if d1 == "benign":
        mimic_kw = False
        if "adnexal" in d2 or "adnexal" in d3:
            fine = DiagnosisClass.BENIGN_ADNEXAL_OR_OTHER
            mimic_kw = True
        elif "nevus" in d34 or "benign melanocytic" in d2:
            fine = DiagnosisClass.NEVUS
        elif any(kw in d34 for kw in _KERATOSIS_KEYWORDS) or "flat melanotic" in d2:
            fine = DiagnosisClass.BENIGN_KERATOSIS
            mimic_kw = True
        elif "dermatofibroma" in d34 or "fibro-histiocytic" in d2:
            fine = DiagnosisClass.DERMATOFIBROMA
            mimic_kw = True
        elif "neurofibroma" in d34:
            fine = DiagnosisClass.BENIGN_ADNEXAL_OR_OTHER
            mimic_kw = True
        elif any(kw in d234 for kw in _VASCULAR_KEYWORDS):
            fine = DiagnosisClass.VASCULAR
        else:
            fine = DiagnosisClass.BENIGN_ADNEXAL_OR_OTHER

        is_hard_mimic = (
            mimic_kw
            or fine
            in {
                DiagnosisClass.BENIGN_KERATOSIS,
                DiagnosisClass.DERMATOFIBROMA,
                DiagnosisClass.BENIGN_ADNEXAL_OR_OTHER,
            }
            or is_histopath
        )
        return TaxonomyMapping(
            fine_class=fine,
            binary_malignant=False,
            is_melanoma=False,
            is_hard_benign_mimic=is_hard_mimic,
        )

    # Fallback when diagnosis_1 is absent
    if "melanoma" in d234:
        return TaxonomyMapping(
            fine_class=DiagnosisClass.MELANOMA,
            binary_malignant=True,
            is_melanoma=True,
            is_hard_benign_mimic=False,
        )
    if "basal cell" in d34:
        return TaxonomyMapping(
            fine_class=DiagnosisClass.BASAL_CELL_CARCINOMA,
            binary_malignant=True,
            is_melanoma=False,
            is_hard_benign_mimic=False,
        )
    if "squamous cell" in d34:
        return TaxonomyMapping(
            fine_class=DiagnosisClass.SQUAMOUS_CELL_CARCINOMA,
            binary_malignant=True,
            is_melanoma=False,
            is_hard_benign_mimic=False,
        )
    if "nevus" in d34:
        return TaxonomyMapping(
            fine_class=DiagnosisClass.NEVUS,
            binary_malignant=False,
            is_melanoma=False,
            is_hard_benign_mimic=is_histopath,
        )
    return TaxonomyMapping(
        fine_class=DiagnosisClass.INDETERMINATE,
        binary_malignant=None,
        is_melanoma=False,
        is_hard_benign_mimic=False,
    )
