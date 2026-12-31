.PHONY: format lint dev

format:
	-docformatter src/cleartissue
	-docformatter tests
	black src/cleartissue/
	black tests/

lint:
	poetry run pylint --disable=C src/


dev: format lint
