import os
import logging
from fastapi import Header, HTTPException
from jose import jwt, JWTError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = os.getenv("ALGORITHM")

if not SECRET_KEY or not ALGORITHM:
    raise RuntimeError("JWT configuration missing")


def verify_jwt_token(authorization: str = Header(...)):
    try:
        scheme, token = authorization.split(" ", 1)

        if scheme.lower() != "bearer":
            raise HTTPException(status_code=401, detail="Invalid authentication scheme")

        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM]
        )

        return payload

    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid authorization header format")
