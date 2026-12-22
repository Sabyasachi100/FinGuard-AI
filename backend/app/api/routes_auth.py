"""Authentication & demo role routes."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import create_access_token, get_current_user, verify_password
from app.database.session import get_db
from app.models.entities import User
from app.schemas.api_schemas import LoginRequest, TokenResponse, UserSummary
from app.services.audit import write_audit_log

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower().strip()).first()
    if not user or not user.is_active or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    token = create_access_token(user.id, user.email, user.role)
    write_audit_log(
        db,
        action="AUTH_LOGIN",
        resource_type="user",
        resource_id=str(user.id),
        user=user,
        details={"role": user.role},
    )
    return TokenResponse(access_token=token, user=UserSummary.model_validate(user))


@router.get("/me", response_model=UserSummary)
def me(user: User = Depends(get_current_user)):
    return UserSummary.model_validate(user)


@router.get("/demo-accounts")
def demo_accounts():
    """Return non-sensitive educational demo account hints (no production secrets)."""
    return {
        "note": "Independent educational prototype demo accounts only.",
        "accounts": [
            {"email": "analyst@finguard.demo", "role": "analyst", "label": "Fraud Analyst"},
            {"email": "admin@finguard.demo", "role": "admin", "label": "Risk Lead / Admin"},
            {"email": "viewer@finguard.demo", "role": "viewer", "label": "Read-Only Viewer"},
        ],
    }
