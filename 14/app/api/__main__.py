from alembic import command
from alembic.config import Config
import uvicorn


def main():
    command.upgrade(Config("alembic.ini"), "head")
    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8000, access_log=False)


if __name__ == "__main__":
    main()
