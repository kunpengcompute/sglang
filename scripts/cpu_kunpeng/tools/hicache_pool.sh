#!/bin/sh
# hicache_pool.sh - HiCache L3 缓存池（KUNPENG_HICACHE_L3_DIR）管理脚本。
#
# 纯 sh + GNU find/awk，无第三方依赖。
# 任何删除动作默认只预览（dry-run），必须加 -f 才真正执行。
#
# 目录结构（HiCacheFile 后端，一页一文件）：
#   {hash}{suffix}.bin          KV 页 blob（全模型 target 各层 + MTP draft 层）
#   d:{hash}{suffix}.bin        draft 页 blob（旧布局）
#   {hash}@idx{suffix}.bin      index-K 页 blob（target 非 skip 层 + draft）
#   {hash}@idks{suffix}.bin     index-K 的 fp8 ue8m0 scale sidecar
#   {hash}{suffix}.s0..s15      PP 装配哨兵（临时）：PP16 每个 stage 一个 0 字节
#                               文件（O_CREAT|O_EXCL），各自独立 inode，避免多个
#                               节点写同一个 4KB 块互相覆盖。整页 .done 建好后由
#                               最后一个写者删掉，稳态不存在；崩溃残留由本脚本回收。
#   {hash}{suffix}.stages       装配表的 writers 数（1 字节，临时）：所有 stage 写
#                               同一个值，读侧据此判定需要几个哨兵（PP4/PP16 混用）。
#   {hash}{suffix}.done         整页完成标记（0 字节）：PP1 写完直接建；PP16/PP4
#                               由写完自己哨兵后看齐 writers 个哨兵的写者创建。
#                               读者一次 stat 即可判定整页可用。
#   index-K blob 不建任何标记：KV 页的 .done 已蕴含其 index-K 写闭。
#
# 页的归组（clean 按时间删除时）：
#   page_base = 去掉 d: 前缀、.bin 后缀、@idx/@idks 及其后内容。
#   同一 base 的 KV/draft/@idx/@idks 与 .done/.stages/.sN 视为一页；
#   clean --days / --date 都按 max(页内 atime, 页内 mtime)（最近活动时间）；
#   只选择存在 .done 的完整页，选中后整页一起删。
#
# 整页删除顺序（clean/size 都遵守）：
#   .done -> .stages -> 数据 blob(.bin) -> .s0..s15 -> 再兜底 .done/.stages
# 先把 .done 删掉让读者立即判定不可用（读者只看 .done 一次 stat），
# 再删 .stages 防止读者按慢路径重建 .done；数据删完后再兜底一次标记，
# 避免和“删 .done 后读者慢路径重建”竞争时留下无 bin 的 .done。
# watch-once 额外调用 orphan，回收 bin 已缺失的半删页与历史残留。
#
# 在线读写与清理互斥：本脚本只用 flock 串行化多个 clean/size/watch 进程，
# 没有修改 HiCacheFile reader。读写中的页靠 GUARD_SECS（默认 600 秒）保护，
# 必须保证 GUARD_SECS 大于 PP 从第一次访问到最后一 stage 读完的最大时间；
# 否则仍可能在删 .done 后让尚未读的 stage 误 miss。

set -u
TAB=$(printf '\t')

DIR="${HICACHE_DIR:-${KUNPENG_HICACHE_L3_DIR:-${SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR:-}}}"
DAYS=0
MAX_GB=0
GUARD_SECS="${HICACHE_POOL_GUARD_SECS:-600}"
INTERVAL=600
LINES=50
JOBS=32
FORCE=0
FILTER=""
CLEAN_DATE=""
DATE_BEFORE=0

usage() {
cat <<'EOF'
用法:
  sh hicache_pool.sh <命令> [数值参数] [选项]

命令:
  info                查看缓存池概览：总量、页文件数量、按天分布
  clean [天数]        删除超过 N 天未使用的页（需指定天数或 --date）
  size  [上限GB]      超过容量上限时，从最久未使用开始删（需指定上限）
  orphan              删除孤儿文件（有 d:/@idxk 但缺少对应 target 文件）
  watch-once          执行一轮清理（clean + size），适合挂 cron
  start               启动后台守护进程，周期性执行 watch-once
  stop                停止后台守护进程
  status              查看守护进程状态与最近日志
  log                 查看守护日志
  -h, --help          显示本帮助

选项:
  --dir <目录>        缓存池目录（默认取 KUNPENG_HICACHE_L3_DIR 或
                      SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR）
  --days <N>          clean/watch 的过期天数（滚动 N×24 小时，非自然日；
                      默认 0，即不按天清理；>0 才启用）
  --date <YYYY-MM-DD> clean 只删除最近活动时间落在该自然日的页（优先于
                      --days；非 --before 默认需晚于 guard，避免删除刚被
                      读取的页）
  --before            配合 --date：删除该日期及之前的所有页
  --max-gb <G>        size/watch 的容量上限 GB（默认 0，即不做容量淘汰；
                      使用 size 或守护时必须显式指定）
  -i, --interval <秒>  守护进程检查间隔，仅 start 使用（默认 600，最小 60）
  -f, --force         真正执行删除
  -j, --jobs <N>      删除/校验并发数（默认 32，1 为串行）
  -n, --lines <N>     log 显示的行数（默认 50）
  --model <子串>      只处理文件名中包含该子串的条目（多模型共用目录时用，
                      例如 --model GLM-5.3）
  -h, --help          显示本帮助

清理规则:
  1) clean --days / --date：按最近活动时间 max(atime, mtime) 筛选完整页
     （有 .done）；--days 删除超过 N 天未使用的页，--date 删除最近活动
     时间落在该自然日的页；均需指定 --days 或 --date，未指定时不删除；
  2) size：超过 --max-gb 时，按 max(atime, mtime) 从最久未使用开始逐页删除；
     文件系统不更新 atime 时（如 dtfs）等价于按写入时间淘汰，脚本会提示；
     clean/size 都带 guard：最近 GUARD_SECS（默认 600，可用
      HICACHE_POOL_GUARD_SECS 设置）内活动过的页不淘汰；guard 应大于 PP
      从第一次访问到最后一 stage 读完的最大时间（不仅是单次读盘时间），
      否则读取中 atime 尚未更新或下游尚未读到该页时仍可能被选中；
  3) --days 与 --max-gb 默认都是 0，即默认不做任何清理；
  4) 默认只预览，加 -f 执行删除；
  5) clean/size 以“页”为单位删除，顺序为 .done -> .stages -> .bin -> .sN，
     删完数据后再兜底一次 .done/.stages，保证不留下半删页；
     clean 按时间选中一页后，会把该页 KV/draft/@idx/@idks 一起删掉；
      watch-once 结束时额外回收孤儿标记文件（bin 已缺失的 .sN/.stages/.done）；
      多个强制清理进程会用 $DIR/.hicache_admin/pool.lock 串行，后到者最多等 300 秒。

后台运行方式（二选一）:

  一、后台常驻
    sh hicache_pool.sh start --days 7 --max-gb 500 -i 600 -f
    -i 为轮询间隔（秒）；status 查看状态，stop 停止，log 查看日志。

  二、cron 定时任务
    执行 crontab -e，写入下面一行并保存，cron 会自动在后台周期执行:
    */10 * * * * KUNPENG_HICACHE_L3_DIR=/your/pool sh /path/hicache_pool.sh watch-once --days 7 --max-gb 500 -f >> /path/hicache_pool.log 2>&1

    该行由“时间规则 + 执行命令”组成：开头的 */10 * * * * 是时间规则
    （字段依次为 分 时 日 月 周），表示每 10 分钟触发一次；其余部分是
    cron 到点执行的命令。
    cron 不继承 shell 环境变量，需用 --dir 或前置 KUNPENG_HICACHE_L3_DIR=...；
    不加 -f 只预览；建议重定向日志，避免 cron 发邮件。

  两种方式任选其一，不要同时启用。

示例:
  # 查看概览与按天分布
  sh hicache_pool.sh info

  # 预览：删除 7 天前的页
  sh hicache_pool.sh clean 7

  # 真正删除 7 天前的页
  sh hicache_pool.sh clean 7 -f

  # 预览：容量控制在 500GB 以内
  sh hicache_pool.sh size 500

  # 只删除最近活动时间在指定自然日的页
  sh hicache_pool.sh clean --date 2026-11-12 -f

  # 删除该日期及之前的所有页
  sh hicache_pool.sh clean --date 2026-11-12 --before -f

  # 清理孤儿文件
  sh hicache_pool.sh orphan -f

  # 后台守护：每 10 分钟检查一次，>7 天或 >500GB 就清理
  sh hicache_pool.sh start --days 7 --max-gb 500 -i 600 -f

  # 只按容量淘汰（默认 --days 0，不做按天清理）
  sh hicache_pool.sh start --max-gb 500 -i 600 -f

  # 多模型共用目录时，只处理 GLM-5.3 的缓存
  sh hicache_pool.sh start --model GLM-5.3 -f
EOF
}

die() {
    echo "错误: $*" >&2
    exit 2
}

need_dir() {
    [ -n "$DIR" ] || die "未指定缓存目录，请用 --dir 或设置 KUNPENG_HICACHE_L3_DIR"
    [ -d "$DIR" ] || die "目录不存在: $DIR"
}

# 强制清理之间串行化。HiCacheFile reader/writer 目前不参与这把锁；
# 在线读写只受页级删除顺序与 guard 保护。
POOL_LOCK_HELD=0
acquire_clean_lock() {
    [ "$FORCE" = 1 ] || return 0
    [ "$POOL_LOCK_HELD" = 1 ] && return 0
    if ! command -v flock >/dev/null 2>&1; then
        echo "警告: 没有 flock，多个清理进程可能并发（建议安装 util-linux）" >&2
        return 0
    fi
    lockdir="$DIR/.hicache_admin"
    mkdir -p "$lockdir" || die "无法创建锁目录: $lockdir"
    exec 9>>"$lockdir/pool.lock" || die "无法打开清理锁"
    if ! flock -w "${HICACHE_POOL_LOCK_WAIT:-300}" 9; then
        die "等待清理锁超时（另一个 clean/size/watch 正在运行）"
    fi
    POOL_LOCK_HELD=1
}

human_gb() {
    awk -v b="$1" 'BEGIN {
        if (b !~ /^[0-9]+$/) b = 0
        printf "%.2f GB", b / 1073741824
    }'
}

# 本地时区偏移（秒），用于把 mtime 的 UTC 日桶换算成本地日期。
local_tz_offset() {
    ltz=$(date +%z)
    lsign=$(printf '%s' "$ltz" | cut -c1)
    lhh=$(printf '%s' "$ltz" | cut -c2-3 | sed 's/^0*//')
    lmm=$(printf '%s' "$ltz" | cut -c4-5 | sed 's/^0*//')
    [ -z "$lhh" ] && lhh=0
    [ -z "$lmm" ] && lmm=0
    loff=$((lhh * 3600 + lmm * 60))
    [ "$lsign" = "-" ] && loff=$((-loff))
    printf '%s\n' "$loff"
}

# 扫描目录：readdir 只取文件名（不 stat），size/atime/mtime 交给并发 stat。
# 每个并发进程写自己的临时文件，避免多进程同时写管道把行截断。
# 输出每行：size atime mtime name（name 允许含空格，读取时必须取整行剩余部分）。
# 用 NUL 分隔 find/xargs，避免带空格的模型名被拆成多个参数。
scan_meta() {
    sm_tmpd=$(mktemp -d) || return 1
    find "$DIR" -maxdepth 1 -type f -name '*.bin' -printf '%f\0' 2>/dev/null |
    xargs -0 -r -P "$JOBS" -n 256 sh -c '
        d=$1; t=$2; shift 2
        ( cd "$d" && stat -c "%s %X %Y %n" -- "$@" ) > "$t/$$" 2>/dev/null
    ' sh "$DIR" "$sm_tmpd"
    cat "$sm_tmpd"/* 2>/dev/null
    rm -rf "$sm_tmpd"
}

# 按顺序删除一个清单里的文件（批内并行，批次之间串行返回）。
# 用于保证阶段顺序：.done -> .stages -> 数据 bin -> .sN -> 兜底 .done/.stages。
rm_stage() {
    [ -s "$1" ] || return 0
    ( cd "$DIR" && xargs -r -d '\n' -P "$JOBS" -n 64 rm -f -- < "$1" )
}

# 删除一个页集合：先让页失活，再删数据，最后删哨兵。
# 读者判定就绪只看 .done；.done 缺失时会检查 .stages 并可能重建 .done，
# 所以数据删完后要再兜底删一次 .done/.stages，避免留下“无 bin 的 .done”。
# 参数：$1=页内所有数据文件清单（.bin，含 KV/draft/@idx/@idks）；
#       $2=页 stem（page_base）清单，一行一个，可含空格。
# 标记文件始终按页 stem 生成；draft 的 d: 前缀和 index-K 的 @idx/@idks
# 后缀不属于标记 stem，不能直接拿 bin 名拼标记。
rm_page_groups() {
    rg_mem=$1
    rg_bases=$2
    rg_tmpd=$(mktemp -d) || die "mktemp 失败"
    rg_done="$rg_tmpd/done"
    rg_stages="$rg_tmpd/stages"
    rg_sn="$rg_tmpd/sn"
    awk -v donef="$rg_done" -v stagesf="$rg_stages" -v snf="$rg_sn" '
    {
        print $0 ".done" > donef
        print $0 ".stages" > stagesf
        for (i = 0; i < 16; i++) print $0 ".s" i > snf
    }' "$rg_bases"

    rm_stage "$rg_done"
    rm_stage "$rg_stages"
    rm_stage "$rg_mem"
    rm_stage "$rg_sn"
    # 兜底：清理期间读者可能按慢路径重建 .done
    rm_stage "$rg_done"
    rm_stage "$rg_stages"
    rm -rf "$rg_tmpd"
}

cmd_info() {
    need_dir
    t0=$(date +%s)
    echo "缓存目录: $DIR"
    daysf=$(mktemp) || die "mktemp 失败"
    totf=$(mktemp) || die "mktemp 失败"
    # 本地时区偏移（秒），把 mtime 的 UTC 日桶换算成本地日期。
    off=$(local_tz_offset)

    scan_meta | awk -v flt="$FILTER" -v daysf="$daysf" -v totf="$totf" -v off="$off" '
    function rec_name(rec) {
        sub(/^[^ ]+ [^ ]+ [^ ]+ /, "", rec)
        return rec
    }
    {
        f = rec_name($0)
        if (flt != "" && index(f, flt) == 0) next
        bytes += $1
        total++
        d = int(($3 + off) / 86400)
        day[d] += $1
        dayn[d]++
        is_d = (substr(f, 1, 2) == "d:")
        is_i = (index(f, "@idxk") > 0)
        if (is_d && is_i)      d_idx++
        else if (is_d)         d_kv++
        else if (is_i)         t_idx++
        else                   t_kv++
    }
    END {
        printf "%d %d\n", total + 0, bytes + 0 > totf
        printf "%d %d %d %d\n", t_kv + 0, t_idx + 0, d_kv + 0, d_idx + 0 > (daysf ".t")
        for (d in day) printf "%d %d %.2f\n", d, dayn[d], day[d] / 1073741824 >> daysf
    }'
    read total bytes < "$totf"
    read t_kv t_idx d_kv d_idx < "$daysf.t"
    echo "文件总数: $total"
    echo "占用空间: $bytes 字节 ($(human_gb "$bytes"))"
    echo ""
    echo "按文件类型:"
    printf "  KV 页 blob      : %d 页\n" "$t_kv"
    printf "  index-K 页 blob : %d 页\n" "$t_idx"
    echo ""
    echo "按写入日期（mtime）:"
    sort -n "$daysf" | while read -r d n g; do
        ds=$(date -d "@$((d * 86400 - off))" +%F)
        printf "  %s  %8d 页  %8.2f GB\n" "$ds" "$n" "$g"
    done
    rm -f "$daysf" "$daysf.t" "$totf"
    echo ""
    echo "耗时: $(( $(date +%s) - t0 )) 秒"
}

cmd_clean() {
    need_dir
    acquire_clean_lock
    t0=$(date +%s)
    now=$(date +%s)
    if [ -n "$CLEAN_DATE" ]; then
        day_start=$(date -d "$CLEAN_DATE 00:00:00" +%s 2>/dev/null) || die "无效日期: $CLEAN_DATE"
        [ "$(date -d "@$day_start" +%F 2>/dev/null)" = "$CLEAN_DATE" ] || die "日期格式应为 YYYY-MM-DD: $CLEAN_DATE"
        end=$((day_start + 86400))
        if [ "$DATE_BEFORE" = 1 ]; then
            start=0
            label="$CLEAN_DATE 及之前未使用的页"
            range_msg="$CLEAN_DATE 及之前（< $(date -d "@$end" '+%F %T')）"
        else
            start=$day_start
            label="最近活动时间在 $CLEAN_DATE 的页"
            range_msg="$(date -d "@$start" '+%F %T') ~ $(date -d "@$end" '+%F %T')"
        fi
    else
        if [ "$DAYS" -le 0 ] 2>/dev/null; then
            echo "未指定过期天数（--days 0），跳过按天清理"
            return 0
        fi
        start=0
        end=$((now - DAYS * 86400))
        label="超过 $DAYS 天未使用的页"
        range_msg="max(atime, mtime) < $(date -d "@$((end - GUARD_SECS))" '+%F %T')（滚动 $DAYS×24 小时，另加 ${GUARD_SECS}s guard）"
    fi
    off=$(local_tz_offset)
    statf=$(mktemp) || die "mktemp 失败"
    dayf=$(mktemp) || die "mktemp 失败"
    listing=$(mktemp) || die "mktemp 失败"
    selbase=$(mktemp) || die "mktemp 失败"
    members=$(mktemp) || die "mktemp 失败"
    readyf=$(mktemp) || die "mktemp 失败"

    # 一次 readdir + 并发 stat，落成清单后按“页”归组：
    # 同一页的 KV/draft(d:)/index-K(@idx)/scale(@idks) 属于同一 base，
    # --days/--date 的最近活动时间取页内 atime 最大值与 mtime 最大值中的较大者，
    # 避免只更新了 KV atime 而其他成员 mtime 较旧导致误删。
    # 只选有 .done 的完整页；活跃 writer 的半成品留给 orphan 回收，避免被
    # clean 按旧 mtime/atime 删掉。
    # 一旦选中就把该页所有文件作为整体删除，避免只删掉其中一部分。
    scan_meta > "$listing"
    find "$DIR" -maxdepth 1 -type f -name '*.done' -printf '%f\n' 2>/dev/null |
    awk '
    {
        s = $0
        sub(/^d:/, "", s)
        sub(/\.done$/, "", s)
        sub(/@idks.*/, "", s)
        sub(/@idx.*/, "", s)
        print s
    }' > "$readyf"

    by_date=0
    [ -n "$CLEAN_DATE" ] && by_date=1
    awk -v start="$start" -v end="$end" -v now="$now" -v flt="$FILTER" -v statf="$statf" -v dayf="$dayf" -v off="$off" -v selbase="$selbase" -v readyf="$readyf" -v guard="$GUARD_SECS" -v by_date="$by_date" '
    function rec_name(rec) {
        sub(/^[^ ]+ [^ ]+ [^ ]+ /, "", rec)
        return rec
    }
    function page_base(name,   s) {
        s = name
        sub(/^d:/, "", s)
        sub(/\.bin$/, "", s)
        sub(/@idks.*/, "", s)
        sub(/@idx.*/, "", s)
        return s
    }
    BEGIN {
        while ((getline line < readyf) > 0) ready[line] = 1
        close(readyf)
    }
    {
        base = page_base(rec_name($0))
        if (!(base in seen)) {
            seen[base] = 1
            order[++nb] = base
        }
        size[base] += $1
        if (!(base in maxat) || $2 > maxat[base]) maxat[base] = $2
        if (!(base in maxmt) || $3 > maxmt[base]) maxmt[base] = $3
    }
    END {
        for (i = 1; i <= nb; i++) {
            b = order[i]
            if (flt != "" && index(b, flt) == 0) continue
            if (!(b in ready)) continue
            t = (maxat[b] > maxmt[b]) ? maxat[b] : maxmt[b]
            if (by_date) {
                if (t < start) continue
                if (end > 0 && t >= end) continue
                if (t + guard >= now) continue
            } else {
                if (t + guard >= end) continue
            }
            print b > selbase
            n++
            s += size[b]
            d = int((t + off) / 86400)
            day[d] += size[b]
            dayn[d]++
        }
        printf "%d %d\n", n + 0, s + 0 > statf
        for (d in day) printf "%d %d %.2f\n", d, dayn[d], day[d] / 1073741824 >> dayf
    }' "$listing"

    if [ "$FORCE" = 1 ] && [ -s "$selbase" ]; then
        # 第二遍：输出选中页的全部数据文件。标记文件按 page_base 生成，
        # 不拿 d:/@idx bin 名直接拼后缀（那些标记并不存在）。
        awk -v selbase="$selbase" -v mem="$members" '
        function rec_name(rec) {
            sub(/^[^ ]+ [^ ]+ [^ ]+ /, "", rec)
            return rec
        }
        function page_base(name,   s) {
            s = name
            sub(/^d:/, "", s)
            sub(/\.bin$/, "", s)
            sub(/@idks.*/, "", s)
            sub(/@idx.*/, "", s)
            return s
        }
        BEGIN { while ((getline line < selbase) > 0) want[line] = 1 }
        {
            name = rec_name($0)
            base = page_base(name)
            if (!(base in want)) next
            print name > mem
        }' "$listing"
        rm_page_groups "$members" "$selbase"
    fi

    read cnt total < "$statf"
    echo "目录: $DIR"
    echo "范围: $range_msg"
    if [ -s "$dayf" ]; then
        sort -n "$dayf" | while read -r d n g; do
            ds=$(date -d "@$((d * 86400 - off))" +%F)
            printf "  %s  %8d 页  %8.2f GB\n" "$ds" "$n" "$g"
        done
    fi
    echo "$label: $cnt 个页"
    if [ "$FORCE" = 1 ]; then
        echo "本次删除 $cnt 个页（含该页全部 bin 与 .done/.stages/.sN），释放 $(human_gb "$total")"
    else
        echo "本次预计删除 $cnt 个页（含该页全部 bin 与 .done/.stages/.sN），释放 $(human_gb "$total")"
    fi
    rm -f "$statf" "$dayf" "$listing" "$selbase" "$members" "$readyf"
    echo "耗时: $(( $(date +%s) - t0 )) 秒"
}

cmd_orphan() {
    need_dir
    acquire_clean_lock
    t0=$(date +%s)
    orphans=$(mktemp) || die "mktemp 失败"

    # draft 文件：去掉 d: 前缀后对应的 target 是否存在。按 64 个一批并发检查。
    find "$DIR" -maxdepth 1 -type f -name 'd:*' -printf '%f\0' 2>/dev/null |
    xargs -0 -r -P "$JOBS" -n 64 sh -c '
        d=$1; flt=$2; shift 2
        for f in "$@"; do
            if [ -n "$flt" ]; then
                case "$f" in *"$flt"*) ;; *) continue ;; esac
            fi
            [ -e "$d/${f#d:}" ] || printf "%s\n" "$f"
        done
    ' sh "$DIR" "$FILTER" >> "$orphans"

    # index-K / scale 文件：去掉 @idx / @idks 后对应的 target KV 是否存在。
    find "$DIR" -maxdepth 1 -type f \( -name '*@idx*' -o -name '*@idks*' \) -printf '%f\0' 2>/dev/null |
    xargs -0 -r -P "$JOBS" -n 64 sh -c '
        d=$1; flt=$2; shift 2
        for f in "$@"; do
            if [ -n "$flt" ]; then
                case "$f" in *"$flt"*) ;; *) continue ;; esac
            fi
            case "$f" in
                *@idks*) kv=${f%%@idks*}${f#*@idks} ;;
                *@idx*)  kv=${f%%@idx*}${f#*@idx} ;;
                *)       continue ;;
            esac
            [ -e "$d/${kv#d:}" ] || printf "%s\n" "$f"
        done
    ' sh "$DIR" "$FILTER" >> "$orphans"

    # PP 装配哨兵 .sN / writers 数 .stages / 完成标记 .done：
    # 去掉后缀后对应的页 blob 是否存在。
    find "$DIR" -maxdepth 1 -type f \( -name '*.s[0-9]' -o -name '*.s1[0-5]' \
        -o -name '*.stages' -o -name '*.done' \) -printf '%f\0' 2>/dev/null |
    xargs -0 -r -P "$JOBS" -n 64 sh -c '
        d=$1; flt=$2; shift 2
        for f in "$@"; do
            if [ -n "$flt" ]; then
                case "$f" in *"$flt"*) ;; *) continue ;; esac
            fi
            case "$f" in
                *.done)   [ -e "$d/${f%.done}.bin" ] || printf "%s\n" "$f" ;;
                *.stages) [ -e "$d/${f%.stages}.bin" ] || printf "%s\n" "$f" ;;
                *)        [ -e "$d/${f%.s*}.bin" ] || printf "%s\n" "$f" ;;
            esac
        done
    ' sh "$DIR" "$FILTER" >> "$orphans"

    cnt=$(wc -l < "$orphans" | tr -d ' ')
    echo "孤儿文件: $cnt 个"
    if [ "$cnt" -gt 0 ]; then
        if [ "$FORCE" = 1 ]; then
            ( cd "$DIR" && xargs -r -d '\n' -P "$JOBS" -n 64 rm -f -- < "$orphans" )
            echo "已删除 $cnt 个孤儿文件"
        else
            head -n 20 "$orphans" | sed 's/^/  [预览] /'
            [ "$cnt" -gt 20 ] && echo "  ..."
        fi
    fi
    rm -f "$orphans"
    echo "耗时: $(( $(date +%s) - t0 )) 秒"
}

cmd_size() {
    need_dir
    acquire_clean_lock
    [ "$MAX_GB" -gt 0 ] 2>/dev/null || die "请指定容量上限：size <GB> 或 --max-gb <GB>"
    t0=$(date +%s)
    limit=$((MAX_GB * 1073741824))
    listing=$(mktemp) || die "mktemp 失败"
    readyf=$(mktemp) || die "mktemp 失败"
    pages=$(mktemp) || die "mktemp 失败"
    sel=$(mktemp) || die "mktemp 失败"
    tbl=$(mktemp) || die "mktemp 失败"
    cntf=$(mktemp) || die "mktemp 失败"
    freedf=$(mktemp) || die "mktemp 失败"
    mem=$(mktemp) || die "mktemp 失败"
    scan_meta > "$listing"
    total=$(awk '{ s += $1 } END { print s + 0 }' "$listing")
    echo "目录: $DIR"
    echo "当前占用: $(human_gb "$total")，上限: ${MAX_GB} GB"
    if [ "$total" -le "$limit" ]; then
        rm -f "$listing" "$readyf" "$pages" "$sel" "$tbl" "$cntf" "$freedf" "$mem"
        echo "未超上限，无需清理"
        return 0
    fi
    need=$((total - limit))
    echo "需释放: $(human_gb "$need")"
    # 容量淘汰必须按“完整页”进行：只在有 .done 的页里选，页面大小含
    # KV/draft/@idx/@idks 全部 bin；选中后整页删除。绝不再按单个 bin
    # 排序切一刀，那样会把同页的 index-K/draft 留给读者，PP 各 stage
    # 会一半命中一半缺失。
    find "$DIR" -maxdepth 1 -type f -name '*.done' -printf '%f\n' 2>/dev/null |
    awk '
    {
        s = $0
        sub(/\.done$/, "", s)
        sub(/@idks.*/, "", s)
        sub(/@idx.*/, "", s)
        print s
    }' > "$readyf"
    awk -v readyf="$readyf" -v OFS="$TAB" '
    function rec_name(rec) {
        sub(/^[^ ]+ [^ ]+ [^ ]+ /, "", rec)
        return rec
    }
    function page_base(name,   s) {
        s = name
        sub(/^d:/, "", s)
        sub(/\.bin$/, "", s)
        sub(/@idks.*/, "", s)
        sub(/@idx.*/, "", s)
        return s
    }
    BEGIN {
        while ((getline line < readyf) > 0) ready[line] = 1
        close(readyf)
    }
    {
        base = page_base(rec_name($0))
        if (!(base in seen)) {
            seen[base] = 1
            order[++nb] = base
        }
        size[base] += $1
        if (!(base in maxat) || $2 > maxat[base]) maxat[base] = $2
        if (!(base in maxmt) || $3 > maxmt[base]) maxmt[base] = $3
    }
    END {
        for (i = 1; i <= nb; i++) {
            b = order[i]
            if (!(b in ready) || size[b] <= 0) continue
            k = (maxat[b] > maxmt[b]) ? maxat[b] : maxmt[b]
            print k, size[b], b
        }
    }' "$listing" > "$pages"
    # （dtfs/nfs 常见），此时 max(atime, mtime) 就等于 mtime。
    if [ "$(awk '$2 > $3 { n++ } END { print n + 0 }' "$listing")" -eq 0 ]; then
        echo "提示: 文件系统未更新 atime，等价于按写入时间(mtime)淘汰"
    fi

    now=$(date +%s)
    guard=$GUARD_SECS
    LC_ALL=C sort -t "$TAB" -k1,1n "$pages" |
    awk -F "$TAB" -v need="$need" -v now="$now" -v guard="$guard" \
        -v flt="$FILTER" -v sel="$sel" -v tb="$tbl" \
        -v cntf="$cntf" -v freedf="$freedf" '
    {
        k = $1
        sz = $2
        name = $3
        if (flt != "" && index(name, flt) == 0) next
        if (freed >= need) next
        if (now - k < guard) next
        print name > sel
        freed += sz
        cnt++
        d = strftime("%F", k)
        dc[d]++
        ds[d] += sz
    }
    END {
        for (d in dc) {
            printf "  %s %8d 个 %8.2f GB\n", d, dc[d],
                   ds[d] / 1073741824 > tb
        }
        printf "%d\n", cnt + 0 > cntf
        printf "%d\n", freed + 0 > freedf
    }'
    cnt=$(cat "$cntf")
    freed=$(cat "$freedf")
    if [ "$cnt" -gt 0 ]; then
        echo "按 max(atime, mtime) 最旧优先，选中:"
        cat "$tbl"
    else
        echo "没有可淘汰的完整页（半成品页只由 orphan 回收）"
    fi
    if [ "$FORCE" = 1 ] && [ "$cnt" -gt 0 ]; then
        awk -v sel="$sel" -v mem="$mem" '
        function rec_name(rec) {
            sub(/^[^ ]+ [^ ]+ [^ ]+ /, "", rec)
            return rec
        }
        function page_base(name,   s) {
            s = name
            sub(/^d:/, "", s)
            sub(/\.bin$/, "", s)
            sub(/@idks.*/, "", s)
            sub(/@idx.*/, "", s)
            return s
        }
        BEGIN { while ((getline line < sel) > 0) want[line] = 1 }
        {
            name = rec_name($0)
            if (page_base(name) in want) print name > mem
        }' "$listing"
        rm_page_groups "$mem" "$sel"
    fi
    if [ "$freed" -lt "$need" ]; then
        echo "警告: 可回收的完整页不足，仍超出上限 $(human_gb "$((need - freed))")；未删除半成品页"
    fi
    if [ "$FORCE" = 1 ]; then
        echo "本次删除 $cnt 个页，释放 $(human_gb "$freed")"
    else
        echo "本次预计删除 $cnt 个页，释放 $(human_gb "$freed")"
    fi
    rm -f "$listing" "$readyf" "$pages" "$sel" "$tbl" "$cntf" "$freedf" "$mem"
    echo "清理结束，耗时 $(( $(date +%s) - t0 )) 秒"
}

cmd_watch_once() {
    if [ "$DAYS" -le 0 ] 2>/dev/null && [ "$MAX_GB" -le 0 ] 2>/dev/null; then
        echo "未指定清理策略（--days / --max-gb），仅回收孤儿文件"
        cmd_orphan
        return 0
    fi
    [ "$DAYS" -gt 0 ] 2>/dev/null && cmd_clean
    [ "$MAX_GB" -gt 0 ] 2>/dev/null && cmd_size
    # 兜底：回收 bin 已缺失的半删页（.sN/.stages/.done）与历史残留
    cmd_orphan
    return 0
}

cmd_daemon() {
    need_dir
    adm="$DIR/.hicache_admin"
    mkdir -p "$adm"
    logf="$adm/daemon.log"
    echo "===== 守护启动 $(date '+%Y-%m-%d %H:%M:%S') dir=$DIR days=$DAYS max_gb=$MAX_GB interval=${INTERVAL}s force=$FORCE =====" >> "$logf"
    while :; do
        {
            echo "----- $(date '+%Y-%m-%d %H:%M:%S') 开始一轮 -----"
            cmd_watch_once
            echo "----- $(date '+%Y-%m-%d %H:%M:%S') 本轮结束 -----"
        } >> "$logf" 2>&1
        if [ -f "$logf" ] && [ "$(wc -c < "$logf")" -gt 10485760 ]; then
            tail -n 1000 "$logf" > "$logf.tmp" && mv "$logf.tmp" "$logf"
        fi
        sleep "$INTERVAL"
    done
}

cmd_start() {
    need_dir
    if [ "$DAYS" -le 0 ] 2>/dev/null && [ "$MAX_GB" -le 0 ] 2>/dev/null; then
        die "请至少指定一种清理策略：--days <N> 或 --max-gb <G>"
    fi
    adm="$DIR/.hicache_admin"
    mkdir -p "$adm"
    pidf="$adm/daemon.pid"
    logf="$adm/daemon.log"
    if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then
        echo "守护进程已在运行 (pid=$(cat "$pidf"))"
        return 0
    fi
    if [ "$FORCE" = 1 ]; then
        if [ -n "$FILTER" ]; then
            nohup sh "$0" __daemon --dir "$DIR" --days "$DAYS" --max-gb "$MAX_GB" -i "$INTERVAL" --model "$FILTER" -f >> "$logf" 2>&1 &
        else
            nohup sh "$0" __daemon --dir "$DIR" --days "$DAYS" --max-gb "$MAX_GB" -i "$INTERVAL" -f >> "$logf" 2>&1 &
        fi
    else
        if [ -n "$FILTER" ]; then
            nohup sh "$0" __daemon --dir "$DIR" --days "$DAYS" --max-gb "$MAX_GB" -i "$INTERVAL" --model "$FILTER" >> "$logf" 2>&1 &
        else
            nohup sh "$0" __daemon --dir "$DIR" --days "$DAYS" --max-gb "$MAX_GB" -i "$INTERVAL" >> "$logf" 2>&1 &
        fi
    fi
    echo $! > "$pidf"
    echo "已启动守护进程 pid=$!  日志: $logf"
}

cmd_stop() {
    [ -n "$DIR" ] || die "未指定缓存目录"
    pidf="$DIR/.hicache_admin/daemon.pid"
    if [ ! -f "$pidf" ]; then
        echo "没有找到 pid 文件: $pidf"
        return 0
    fi
    pid=$(cat "$pidf")
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null
        echo "已停止守护进程 pid=$pid"
    else
        echo "进程 $pid 不存在，清理 pid 文件"
    fi
    rm -f "$pidf"
}

cmd_status() {
    [ -n "$DIR" ] || die "未指定缓存目录"
    pidf="$DIR/.hicache_admin/daemon.pid"
    logf="$DIR/.hicache_admin/daemon.log"
    if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then
        echo "守护进程运行中: pid=$(cat "$pidf")"
    else
        echo "守护进程未运行"
    fi
    echo "日志: $logf"
    [ -f "$logf" ] && tail -n 5 "$logf"
}

cmd_log() {
    [ -n "$DIR" ] || die "未指定缓存目录"
    logf="$DIR/.hicache_admin/daemon.log"
    [ -f "$logf" ] || { echo "日志不存在: $logf"; return 0; }
    tail -n "$LINES" "$logf"
}

# ---------------- 参数解析 ----------------
CMD=${1:-help}
[ $# -gt 0 ] && shift
case "$CMD" in
    clean) case "${1:-}" in ''|*[!0-9]*) ;; *) DAYS=$1; shift ;; esac ;;
    size)  case "${1:-}" in ''|*[!0-9]*) ;; *) MAX_GB=$1; shift ;; esac ;;
esac

while [ $# -gt 0 ]; do
    case "$1" in
        --dir|--days|--max-gb|-i|--interval|-n|--lines|--model|-j|--jobs|--date)
            [ $# -ge 2 ] || die "$1 缺少参数值" ;;
    esac
    case "$1" in
        --dir)          DIR=$2; shift 2 ;;
        --days)         DAYS=$2; shift 2 ;;
        --max-gb)       MAX_GB=$2; shift 2 ;;
        -i|--interval)  INTERVAL=$2; shift 2 ;;
        -j|--jobs)      JOBS=$2; shift 2 ;;
        -n|--lines)     LINES=$2; shift 2 ;;
        --model)        FILTER=$2; shift 2 ;;
        --date)         CLEAN_DATE=$2; shift 2 ;;
        --before)       DATE_BEFORE=1; shift ;;
        -f|--force)     FORCE=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              die "未知参数: $1（用 -h 查看帮助）" ;;
    esac
done

case "$INTERVAL" in
    ''|*[!0-9]*) die "--interval 必须是整数秒" ;;
esac
[ "$INTERVAL" -ge 60 ] || INTERVAL=60

case "$DAYS" in
    ''|*[!0-9]*) die "--days 必须是非负整数" ;;
esac
case "$MAX_GB" in
    ''|*[!0-9]*) die "--max-gb 必须是非负整数" ;;
esac
case "$GUARD_SECS" in
    ''|*[!0-9]*) die "HICACHE_POOL_GUARD_SECS 必须是非负整数" ;;
esac
case "$LINES" in
    ''|*[!0-9]*) die "--lines 必须是非负整数" ;;
esac
case "$JOBS" in
    ''|*[!0-9]*) die "--jobs 必须是正整数" ;;
esac
[ "$JOBS" -ge 1 ] || JOBS=1
[ "$JOBS" -gt 64 ] && JOBS=64

case "$CMD" in
    info)       cmd_info ;;
    clean)      cmd_clean ;;
    size)       cmd_size ;;
    orphan)     cmd_orphan ;;
    watch-once) cmd_watch_once ;;
    start)      cmd_start ;;
    stop)       cmd_stop ;;
    status)     cmd_status ;;
    log)        cmd_log ;;
    __daemon)   cmd_daemon ;;
    help|-h|--help) usage ;;
    *)          echo "未知命令: $CMD" >&2; usage; exit 2 ;;
esac
