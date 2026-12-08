.PHONY: up ps smoke data run run-serial test bench clean-ranks down

up:
	docker compose up -d --build

ps:
	docker compose ps

smoke:
	docker compose exec -u student -w /home/student/work node0 bash -lc "touch .perm_test && rm .perm_test && echo 'PERM_OK'"
	docker compose exec -u student -w /home/student/work node0 bash -lc "ssh node1 hostname && ssh node2 hostname"
	docker compose exec -u student -w /home/student/work node0 bash -lc "mpirun --hostfile hostfile -n 6 hostname | sort | uniq -c"
	docker compose exec -u student -w /home/student/work node0 bash -lc "python3 -c 'import mpi4py, numpy; from mpi4py import MPI; print(\"Python\", __import__(\"sys\").version.split()[0], \"mpi4py\", mpi4py.__version__, \"numpy\", numpy.__version__)'"

data:
	docker compose exec -u student -w /home/student/work node0 bash -lc "bash data/download.sh"

run-serial:
	docker compose exec -u student -w /home/student/work node0 bash -lc "PYTHONPATH=/home/student/work python3 -m src.serial.nbody_serial --input data/sample/sample_n240_seed42.npz --steps 100 --dt 0.005 --softening 0.05 --energy-every 10"

run: run-serial

clean-ranks:
	@for n in node0 node1 node2; do \
		docker exec $$n pkill -x mpirun 2>/dev/null || true; \
		docker exec $$n pkill -x orted 2>/dev/null || true; \
	done
	@echo "Cleaned leftover MPI processes on node0, node1, node2."

test:
	@echo "Phase 2 not implemented yet. Run 'make run-serial' for Phase 1 baseline verification."

bench:
	@echo "Phase 3 not implemented yet. Run 'make run-serial' for Phase 1 baseline verification."

down:
	docker compose down
