export const series = [
    ["eval/episode_reward_per_step", "Evaluation reward per step"],
    ["training/total_loss", "Total loss"],
    ["training/policy_loss", "Policy loss"],
    ["training/v_loss", "Value loss"],
    ["training/entropy_loss", "Entropy loss"],
] as const;
export function curvePoints(text: string, key: string): [number, number][] {
    return text
        .split("\n")
        .slice(0, -1)
        .flatMap((line) => {
            if (!line.trim()) return [];
            const record = JSON.parse(line);
            return Number.isFinite(record.steps) && Number.isFinite(record[key])
                ? [[record.steps, record[key]]]
                : [];
        });
}
export function trainingPoints(
    metrics: string,
    evaluations: string,
    key: string,
): [number, number][] {
    const points = curvePoints(metrics, key);
    if (!key.startsWith("eval/")) return points;
    const initial = evaluations
        .split("\n")
        .slice(0, -1)
        .filter(Boolean)
        .map((line) => JSON.parse(line))
        .find((record) => record.steps === 0);
    return initial ? [[0, initial.rewardPerStep], ...points] : points;
}
export function drawCurves(metrics: string, evaluations: string, host: HTMLElement) {
    host.replaceChildren(
        ...series.map(([key, title]) => {
            const points = trainingPoints(metrics, evaluations, key);
            const section = document.createElement("div");
            const heading = document.createElement("h2");
            heading.textContent = key.startsWith("training/") ? `${title} (unitless)` : title;
            section.append(heading);
            if (!points.length) {
                section.append("Waiting for measurements…");
                return section;
            }
            const min = Math.min(...points.map((p) => p[1]));
            const max = Math.max(...points.map((p) => p[1]));
            const end = Math.max(1, ...points.map((p) => p[0]));
            const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
            svg.setAttribute("viewBox", "0 0 320 128");
            svg.setAttribute("role", "img");
            svg.setAttribute("aria-label", `${title} against environment steps`);
            const path = document.createElementNS(svg.namespaceURI, "polyline");
            path.setAttribute(
                "points",
                points
                    .map(
                        ([x, y]) =>
                            `${48 + (x / end) * 264},${88 - ((y - min) / (max - min || 1)) * 72}`,
                    )
                    .join(" "),
            );
            svg.append(path);
            for (const [x, y] of points) {
                const dot = document.createElementNS(svg.namespaceURI, "circle");
                dot.setAttribute("cx", String(48 + (x / end) * 264));
                dot.setAttribute("cy", String(88 - ((y - min) / (max - min || 1)) * 72));
                dot.setAttribute("r", "2");
                svg.append(dot);
            }
            for (const [x, y, label] of [
                [0, 20, max.toPrecision(3)],
                [0, 88, min.toPrecision(3)],
                [48, 108, "0"],
                [240, 108, end.toLocaleString()],
                [96, 128, "Environment steps"],
            ] as const) {
                const text = document.createElementNS(svg.namespaceURI, "text");
                text.setAttribute("x", String(x));
                text.setAttribute("y", String(y));
                text.textContent = label;
                svg.append(text);
            }
            section.append(svg);
            return section;
        }),
    );
}
