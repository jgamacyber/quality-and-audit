#!/bin/bash
# Mini-cluster Slurm (1 controlador + 2 nós) com configuração segura de referência (linha de base do testbed).
set -e
ROLE=$1
mkdir -p /etc/slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm /etc/munge
# chave munge determinística do testbed (não é segredo real: ambiente sintético isolado, sem rede)
printf 'crossmap-testbed-munge-key-%064d' 0 > /etc/munge/munge.key
chown munge:munge /etc/munge/munge.key 2>/dev/null || true
chmod 0400 /etc/munge/munge.key
cat > /etc/slurm/slurm.conf <<'CONF'
ClusterName=crossmap
SlurmctldHost=hpc-ctl
AuthType=auth/munge
CryptoType=crypto/munge
MpiDefault=none
ProctrackType=proctrack/linuxproc
SlurmUser=slurm
SlurmctldPort=6817
SlurmdPort=6818
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
PrivateData=accounts,jobs,reservations,usage,users
EnforcePartLimits=ALL
AccountingStorageEnforce=associations,limits,qos
JobAcctGatherType=jobacct_gather/linux
NodeName=hpc-n[1-2] CPUs=2 State=UNKNOWN
PartitionName=batch Nodes=hpc-n[1-2] Default=YES MaxTime=24:00:00 State=UP RootOnly=NO DisableRootJobs=YES
CONF
chown root:root /etc/slurm/slurm.conf; chmod 0644 /etc/slurm/slurm.conf
chown slurm:slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm 2>/dev/null || true
chmod 0700 /var/spool/slurmctld; chmod 0750 /var/log/slurm
echo "$ROLE" > /etc/crossmap-role
