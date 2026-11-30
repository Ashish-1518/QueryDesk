from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from authlib.integrations.starlette_client import OAuth
from authlib.integrations.base_client.errors import OAuthError
import httpx

from ..config import settings
from ..dependencies import get_current_user
from ..models.schemas import UserInfo

# ---------------------------------------------------------------------------
# OAuth client — registered at import time; metadata is fetched lazily on
# the first real request (no network call at startup).
# ---------------------------------------------------------------------------

oauth = OAuth()
oauth.register(
    name="google",
    client_id=settings.google_client_id,
    client_secret=settings.google_client_secret,
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={
        "scope": "openid email profile",
    },
    authorize_params={"state": "bypass"},
)

# ---------------------------------------------------------------------------
# Browser-facing OAuth routes  (prefix: /auth/google)
# ---------------------------------------------------------------------------

oauth_router = APIRouter(prefix="/auth/google", tags=["auth"])


@oauth_router.get("/login")
async def google_login(request: Request):
    """
    Step 1: Redirect the browser to Google's OAuth 2.0 consent screen.
    Authlib generates and stores a CSRF state token in the session automatically.
    """
    return await oauth.google.authorize_redirect(
        request, settings.google_redirect_uri
    )


@oauth_router.get("/callback")
async def google_callback(request: Request):
    # 1. Get the code from Google
    code = request.query_params.get("code")
    if not code:
        raise HTTPException(status_code=400, detail="Missing code parameter")

    # 2. Manually POST to Google's token endpoint (No PKCE, no code_verifier needed)
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": settings.google_client_id,
                "client_secret": settings.google_client_secret,
                "redirect_uri": settings.google_redirect_uri,
                "grant_type": "authorization_code",
            }
        )
        
        if response.status_code != 200:
            raise HTTPException(
                status_code=400, 
                detail=f"Google token exchange failed: {response.text}"
            )
            
        token_data = response.json()

    # 3. Get user info using the access token
    async with httpx.AsyncClient() as client:
        userinfo_response = await client.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {token_data['access_token']}"}
        )
        userinfo_response.raise_for_status()
        user_info = userinfo_response.json()

    # 4. Save to session and redirect
    request.session["user"] = {
        "sub": user_info["sub"],
        "email": user_info.get("email", ""),
        "name": user_info.get("name", ""),
        "picture": user_info.get("picture", ""),
    }
    return RedirectResponse(url="/app", status_code=status.HTTP_303_SEE_OTHER)


@oauth_router.get("/logout")
async def logout(request: Request):
    """Clears the signed session cookie and redirects to the app root."""
    request.session.clear()
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


# ---------------------------------------------------------------------------
# API routes  (prefix: /api/auth — mounted separately in main.py)
# ---------------------------------------------------------------------------

api_auth_router = APIRouter(prefix="/api/auth", tags=["auth"])


@api_auth_router.get("/me", response_model=UserInfo)
async def me(user: dict = Depends(get_current_user)):
    """
    Returns the current user's profile from the session.
    Frontend calls this on page load to determine auth state.
    Returns 401 if not logged in.
    """
    return UserInfo(**user)
