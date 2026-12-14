.PHONY: build up ps smoke ray-up ray-down smoke-ray data run run-serial run-mpi run-ring run-ray test bench web web-data clean-ranks down

build:
	docker compose up -d --build

up:
	docker compose up -d

ps:
	docker compose ps

smoke:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "touch .perm_test && rm .perm_test && echo 'PERM_OK'"
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "for n in node1 node2 node3 node4; do ssh \$$n hostname; done"
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "mpirun --hostfile hostfile -n 10 hostname | sort | uniq -c"
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "python3 -c 'import mpi4py, numpy, ray; print(\"Python\", __import__(\"sys\").version.split()[0], \"mpi4py\", mpi4py.__version__, \"numpy\", numpy.__version__, \"ray\", ray.__version__)'"

ray-up:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "bash src/distributed/ray_up.sh"

ray-down:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "bash src/distributed/ray_down.sh"

smoke-ray: ray-up
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "PYTHONPATH=/home/student/work python3 -c 'import socket, time, ray; from src.distributed.ray_connect import connect; connect(); f = ray.remote(lambda _: (time.sleep(0.2), socket.gethostname())[1]); hosts = ray.get([f.remote(i) for i in range(10)]); from collections import Counter; print(\"Ray CPUs:\", int(ray.cluster_resources()[\"CPU\"]), \"Tasks per node:\", dict(sorted(Counter(hosts).items())))'"

data:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "bash data/download.sh"

run-serial:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "PYTHONPATH=/home/student/work python3 -m src.serial.nbody_serial --input data/sample/sample_n240_seed42.npz --steps 100 --dt 0.005 --softening 0.05 --energy-every 10"

run-mpi:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "PYTHONPATH=/home/student/work mpirun --hostfile hostfile -n 10 python3 -m src.distributed.nbody_mpi --input data/sample/sample_n240_seed42.npz --steps 100 --dt 0.005 --softening 0.05 --mode allgather --energy-every 10"

run-ring:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "PYTHONPATH=/home/student/work mpirun --hostfile hostfile -n 10 python3 -m src.distributed.nbody_mpi --input data/sample/sample_n240_seed42.npz --steps 100 --dt 0.005 --softening 0.05 --mode ring --energy-every 10"

run-ray:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "python3 -c \"import socket; socket.create_connection(('node0', 6379), timeout=1).close()\" 2>/dev/null || bash src/distributed/ray_up.sh"
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "PYTHONPATH=/home/student/work python3 -m src.distributed.nbody_ray --input data/sample/sample_n240_seed42.npz --steps 100 --dt 0.005 --softening 0.05 --workers 10 --warmup --energy-every 10"

run: run-serial run-mpi run-ring run-ray

clean-ranks:
	@for n in node0 node1 node2 node3 node4; do \
		docker exec $$n pkill -x mpirun 2>/dev/null || true; \
		docker exec $$n pkill -x orted 2>/dev/null || true; \
	done
	@echo "Cleaned leftover MPI processes on node0..node4."

test:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "python3 -c \"import socket; socket.create_connection(('node0', 6379), timeout=1).close()\" 2>/dev/null || bash src/distributed/ray_up.sh"
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "PYTHONPATH=/home/student/work python3 -m tests.test_correctness"

bench:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "bash benchmarks/run_benchmarks.sh"

web-data:
	docker compose exec -T -u student -w /home/student/work node0 bash -lc "python3 web/export_data.py"

web:
	@echo "Open http://localhost:8080 in your browser (Ctrl+C to stop)"
	python3 -m http.server 8080 --directory web

down:
	docker compose down
