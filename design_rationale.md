
# Design Rationale

## Architecture
The project uses a modular architecture separating:
- training
- serving
- configuration
- testing

## Model Choice
Logistic Regression was selected because it is:
- interpretable
- lightweight
- fast for inference
- easy to maintain

## Artifact Strategy
Serialized sklearn pipeline ensures training/inference parity.

## API Design
FastAPI was selected because of:
- automatic OpenAPI docs
- strong schema validation
- high performance

## Future Improvements
- Add monitoring
- Add CI/CD
- Add drift detection
- Use feature store
