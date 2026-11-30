from fastapi import Request, HTTPException, status


async def get_current_user(request: Request) -> dict:
    """
    Reads the user dict from the Starlette signed session cookie, populated
    by /auth/google/callback. Raises HTTP 401 if the session is absent or
    has no 'sub' claim (i.e., the user is not logged in or the session expired).

    Returns a dict with keys: sub, email, name, picture
    """
    user = request.session.get("user")
    if not user or not user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in with Google.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
