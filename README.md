# Password Strength Checker (FastAPI + HTML frontend)

```
password-strength-app/
├── backend/
│   ├── main.py             # FastAPI app: API + serves the frontend
│   ├── requirements.txt
│   └── models/
│       ├── password_model.pkl   # scikit-learn decision tree
│       └── password_model.h5    # Keras neural network
└── frontend/
    └── index.html          # UI (calls the API with fetch)
```

## Run

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000 (frontend) or http://localhost:8000/docs (interactive API docs).

## API

| Method | Path           | Body / Result |
|--------|----------------|---------------|
| GET    | `/api/health`  | Status, feature list, decision-tree feature importance |
| POST   | `/api/predict` | `{"password": "...", "model": "both" \| "decision_tree" \| "neural_network"}` |

Example:

```bash
curl -X POST localhost:8000/api/predict -H "Content-Type: application/json" \
     -d '{"password":"Tr0ub4dor&3xK9!zQ"}'
```

## Notes

- Features (in order): `length, uppercase, lowercase, digits, special` (counts). Classes: 0 = Weak, 1 = Medium, 2 = Strong.
- The `.h5` model is run with NumPy + h5py, so TensorFlow is not needed.
- The decision tree only splits on length (<=7 Weak, 8-13 Medium, 14+ Strong). Passwords like `password` or `P@ssw0rd!` are rated Medium because they are 8-9 characters long. The models do not check common-password lists.
- Passwords are sent by POST and never logged or stored.
