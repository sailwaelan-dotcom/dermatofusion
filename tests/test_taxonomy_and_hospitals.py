"""Unit tests for diagnosis_1-first taxonomy and hospital canonicalization."""

from dermatofusion.data.hospitals import canonicalize_hospital, recanonicalize_records
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.data.taxonomy import DiagnosisClass, map_isic_taxonomy


def test_benign_adnexal_does_not_leak_to_bcc() -> None:
    res = map_isic_taxonomy(
        diagnosis_1="Benign",
        diagnosis_2="Adnexal epithelial proliferations",
        diagnosis_3="Trichoblastoma",
        confirm_type="histopathology",
    )
    assert res.fine_class == DiagnosisClass.BENIGN_ADNEXAL_OR_OTHER
    assert res.binary_malignant is False
    assert res.is_melanoma is False
    assert res.is_hard_benign_mimic is True


def test_malignant_adnexal_maps_to_bcc_and_melanoma_maps_correctly() -> None:
    bcc = map_isic_taxonomy("Malignant", "Adnexal epithelial", "Basal cell carcinoma")
    assert bcc.fine_class == DiagnosisClass.BASAL_CELL_CARCINOMA
    assert bcc.binary_malignant is True

    mel = map_isic_taxonomy("Malignant", "Melanocytic proliferations", "Melanoma in situ")
    assert mel.fine_class == DiagnosisClass.MELANOMA
    assert mel.binary_malignant is True
    assert mel.is_melanoma is True

    scc = map_isic_taxonomy("Malignant", "Epidermal proliferations", "Squamous cell carcinoma")
    assert scc.fine_class == DiagnosisClass.SQUAMOUS_CELL_CARCINOMA
    assert scc.binary_malignant is True


def test_hard_benign_mimics_flagged() -> None:
    for d3 in ("Lichen planus like keratosis", "Solar lentigo", "Verruca", "Seborrheic keratosis"):
        res = map_isic_taxonomy("Benign", "Epidermal", d3)
        assert res.fine_class == DiagnosisClass.BENIGN_KERATOSIS
        assert res.is_hard_benign_mimic is True

    nf = map_isic_taxonomy("Benign", "Soft tissue", "Neurofibroma")
    assert nf.fine_class == DiagnosisClass.BENIGN_ADNEXAL_OR_OTHER
    assert nf.is_hard_benign_mimic is True

    df = map_isic_taxonomy("Benign", "Fibro-histiocytic", "Dermatofibroma")
    assert df.fine_class == DiagnosisClass.DERMATOFIBROMA
    assert df.is_hard_benign_mimic is True

    nev_clin = map_isic_taxonomy(
        "Benign", "Benign melanocytic", "Nevus", confirm_type="serial imaging"
    )
    assert nev_clin.fine_class == DiagnosisClass.NEVUS
    assert nev_clin.is_hard_benign_mimic is False

    nev_hist = map_isic_taxonomy(
        "Benign", "Benign melanocytic", "Nevus", confirm_type="histopathology"
    )
    assert nev_hist.is_hard_benign_mimic is True

    # Unspecified clinical benign (e.g., ISIC 2020 serial imaging) is NOT a hard mimic
    unspec_clin = map_isic_taxonomy(
        "Benign", None, None, confirm_type="serial imaging showing no change"
    )
    assert unspec_clin.fine_class == DiagnosisClass.BENIGN_ADNEXAL_OR_OTHER
    assert unspec_clin.binary_malignant is False
    assert unspec_clin.is_hard_benign_mimic is False

    unspec_hist = map_isic_taxonomy("Benign", None, None, confirm_type="histopathology")
    assert unspec_hist.is_hard_benign_mimic is True

    pbk = map_isic_taxonomy(
        "Benign",
        "Benign epidermal proliferations",
        "Pigmented benign keratosis",
        confirm_type="histopathology",
    )
    assert pbk.fine_class == DiagnosisClass.BENIGN_KERATOSIS
    assert pbk.is_hard_benign_mimic is True

    indet = map_isic_taxonomy("Indeterminate", "Epidermal", "Actinic keratosis")
    assert indet.fine_class == DiagnosisClass.ACTINIC_KERATOSIS_OR_IEC
    assert indet.binary_malignant is None


def test_hospital_canonicalization() -> None:
    assert canonicalize_hospital("Hospital Clínic de Barcelona").cluster == "barcelona"
    assert canonicalize_hospital("Hospital Clinic de Barcelona", 249).is_named_loho_site is True
    assert canonicalize_hospital("MILK study team", 425).cluster == "vienna_queensland_milk"
    assert (
        canonicalize_hospital("ViDIR Group, Medical University of Vienna").cluster
        == "vienna_queensland_milk"
    )
    assert (
        canonicalize_hospital("University of Queensland Diamantina").cluster
        == "vienna_queensland_milk"
    )
    assert canonicalize_hospital("Memorial Sloan Kettering Cancer Center", 163).cluster == "mskcc"
    assert canonicalize_hospital("Hospital Italiano de Buenos Aires", 175).cluster == "hiba"
    assert canonicalize_hospital("Sydney Melanoma Diagnostic Center").cluster == "sydney_rpa"
    assert canonicalize_hospital("Imperial College London", 399).cluster == "imperial_derm12345"
    assert canonicalize_hospital("Anonymous").cluster == "anonymous"
    assert canonicalize_hospital(None).cluster == "anonymous"


def test_hospital_multi_collection_promotion_and_precedence() -> None:
    # Anonymous MSK-1..5 / PROVe-AI records promoted via source_collection_ids
    assert canonicalize_hospital("Anonymous", source_collection_ids=[65, 290]).cluster == "mskcc"
    assert canonicalize_hospital("Anonymous", source_collection_ids=[289]).cluster == "mskcc"
    assert canonicalize_hospital("Anonymous", source_collection_ids=[218]).cluster == "mskcc"

    # Multi-site challenge/benchmark collections alone must NOT promote anonymous
    assert canonicalize_hospital("Anonymous", source_collection_ids=[65, 70, 571]).cluster == (
        "anonymous"
    )

    # Explicit attribution takes precedence over noisy collection IDs
    info_hiba = canonicalize_hospital(
        "Hospital Italiano de Buenos Aires", source_collection_ids=[65, 290]
    )
    assert info_hiba.cluster == "hiba"

    # Other single-site collections & attributions
    assert canonicalize_hospital("Anonymous", source_collection_ids=[215]).cluster == "sydney_rpa"
    ms_info = canonicalize_hospital("MEL-SELF Trial", source_collection_ids=[485])
    assert ms_info.cluster == "mel_self_mobile"
    assert ms_info.train_only_warning == "patient_mobile_teledermoscopy_no_malignant_biopsy"
    ms_url_info = canonicalize_hospital(
        "MEL-SELF Trial, https://www.sydney.edu.au/medicine-health/our-research/research-centres/melself-project.html"
    )
    assert ms_url_info.cluster == "mel_self_mobile"
    assert ms_url_info.is_commercial_external_site is False
    assert canonicalize_hospital("Anonymous", source_collection_ids=[176, 251]).cluster == "hiba"
    assert canonicalize_hospital("Anonymous", source_collection_ids=[410]).cluster == (
        "ids_bald_acral"
    )
    assert canonicalize_hospital("Anonymous", source_collection_ids=[534]).cluster == "chile_sk"
    assert canonicalize_hospital("Andreas Syggros Hospital, Athens").cluster == "athens"
    assert canonicalize_hospital("University Hospital Basel").cluster == (
        "other_university_hospital_basel"
    )


def test_recanonicalize_records() -> None:
    recs = [
        ISICRecord(
            isic_id="ISIC_MS_1",
            attribution="MEL-SELF Trial, https://www.sydney.edu.au/melself",
            hospital_cluster="sydney_rpa",
            source_collection_ids=[485],
        ),
        ISICRecord(
            isic_id="ISIC_RPA_1",
            attribution="Sydney Melanoma Diagnostic Center at Royal Prince Alfred Hospital",
            hospital_cluster="sydney_rpa",
            source_collection_ids=[215],
        ),
    ]
    updated, transitions = recanonicalize_records(recs)
    assert transitions == {"sydney_rpa->mel_self_mobile": 1}
    assert updated[0].hospital_cluster == "mel_self_mobile"
    assert updated[1].hospital_cluster == "sydney_rpa"
