"""AI package: surrogate feature engineering, datasets, training and prediction."""
from ai.features import derive_features, derive_targets, features_to_vector, vector_to_features, FeatureError  # noqa: F401
from ai.dataset import (  # noqa: F401
    DatasetBundle, SYNTHETIC_SOURCE, USER_CSV_SOURCE, generate_dataset, save_dataset,
    load_external_csv, list_saved_datasets,
)
from ai.models import (  # noqa: F401
    TrainConfig, MODEL_LABELS, MODEL_NOTES, train_model, available_model_types,
    unavailable_model_types, model_unavailable_reason, build_estimator, default_params,
)
from ai.predict import PredictionEngine, PredictionResult, compare_with_solver  # noqa: F401
from ai import registry  # noqa: F401
