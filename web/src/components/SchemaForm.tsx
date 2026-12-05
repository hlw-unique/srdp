import { useMemo, useState } from "react";
import type { JsonSchema } from "../types";

function resolve(schema: JsonSchema, root: JsonSchema): JsonSchema {
  if (schema?.$ref) {
    const name = schema.$ref.split("/").pop() as string;
    return (root as any).$defs?.[name] ?? {};
  }
  return schema;
}

function setPath(source: any, path: (string | number)[], value: unknown): any {
  if (path.length === 0) return value;
  const [head, ...rest] = path;
  if (Array.isArray(source)) {
    const copy = [...source];
    copy[head as number] = setPath(copy[head as number], rest, value);
    return copy;
  }
  const copy = { ...(source ?? {}) };
  copy[head as string] = setPath(copy[head as string], rest, value);
  return copy;
}

const SECTION_LABELS: Record<string, string> = {
  geomag: "地磁场",
  trajectory: "航迹与采样",
  target: "目标",
  aircraft: "载机干扰 (TL)",
  wave: "海浪",
  diurnal: "地磁日变",
  sensor: "传感器",
  denoise: "去噪",
  detection: "检测",
  snr: "信噪比控制",
};

type FieldProps = {
  name: string;
  schema: JsonSchema;
  root: JsonSchema;
  value: unknown;
  onChange: (value: unknown) => void;
};

function Field({ name, schema, root, value, onChange }: FieldProps) {
  const resolved = resolve(schema, root);
  const label = name.replace(/_/g, " ");
  const unit = resolved.unit ? ` (${resolved.unit})` : "";

  if (resolved.enum) {
    return (
      <label className="field">
        <span className="field-label" title={resolved.description}>{label}</span>
        <select value={String(value ?? resolved.default ?? "")} onChange={(e) => onChange(e.target.value)}>
          {resolved.enum.map((option) => (
            <option key={String(option)} value={String(option)}>
              {String(option)}
            </option>
          ))}
        </select>
      </label>
    );
  }

  if (resolved.type === "boolean") {
    return (
      <label className="field field-inline">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
        />
        <span className="field-label" title={resolved.description}>{label}</span>
      </label>
    );
  }

  if (resolved.type === "number" || resolved.type === "integer") {
    return (
      <label className="field">
        <span className="field-label" title={resolved.description}>
          {label}
          {unit}
        </span>
        <input
          type="number"
          value={value === undefined || value === null ? "" : Number(value)}
          step="any"
          min={resolved.minimum}
          max={resolved.maximum}
          onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}
        />
      </label>
    );
  }

  if (resolved.type === "array") {
    const items = resolved.items ?? {};
    const text = Array.isArray(value) ? JSON.stringify(value) : "";
    return (
      <label className="field">
        <span className="field-label" title={resolved.description}>
          {label}
        </span>
        <input
          type="text"
          defaultValue={text}
          onBlur={(e) => {
            try {
              const parsed = JSON.parse(e.target.value);
              if (Array.isArray(parsed)) onChange(parsed);
            } catch {
              e.target.value = text;
            }
          }}
        />
        {items.type === "array" ? <span className="hint">JSON 二维数组</span> : null}
      </label>
    );
  }

  return null;
}

function ObjectGroup({
  name,
  schema,
  root,
  value,
  onChange,
  depth,
}: {
  name: string;
  schema: JsonSchema;
  root: JsonSchema;
  value: unknown;
  onChange: (value: unknown) => void;
  depth: number;
}) {
  const resolved = resolve(schema, root);
  const properties = resolved.properties ?? {};
  const [open, setOpen] = useState(depth < 2);

  return (
    <div className="group">
      <button className="group-head" onClick={() => setOpen(!open)} type="button">
        <span>{SECTION_LABELS[name] ?? resolved.title ?? name}</span>
        <span className="chev">{open ? "−" : "+"}</span>
      </button>
      {open ? (
        <div className="group-body">
          {Object.entries(properties).map(([key, childSchema]) => {
            const childValue = (value as any)?.[key];
            const resolvedChild = resolve(childSchema, root);
            if (resolvedChild.properties) {
              return (
                <ObjectGroup
                  key={key}
                  name={key}
                  schema={childSchema}
                  root={root}
                  value={childValue}
                  onChange={(next) =>
                    onChange(setPath(value ?? {}, [key], next))
                  }
                  depth={depth + 1}
                />
              );
            }
            return (
              <Field
                key={key}
                name={key}
                schema={childSchema}
                root={root}
                value={childValue}
                onChange={(next) => onChange(setPath(value ?? {}, [key], next))}
              />
            );
          })}
        </div>
      ) : null}
    </div>
  );
}

export function SchemaForm({
  schema,
  value,
  onChange,
}: {
  schema: JsonSchema;
  value: Record<string, unknown>;
  onChange: (value: Record<string, unknown>) => void;
}) {
  const groups = useMemo(() => Object.entries(schema.properties ?? {}), [schema]);

  return (
    <div className="schema-form">
      {groups.map(([key, childSchema]) => {
        const childValue = (value as any)?.[key];
        const resolved = resolve(childSchema, schema);
        if (resolved.properties) {
          return (
            <ObjectGroup
              key={key}
              name={key}
              schema={childSchema}
              root={schema}
              value={childValue ?? {}}
              onChange={(next) => onChange(setPath(value, [key], next))}
              depth={1}
            />
          );
        }
        return (
          <Field
            key={key}
            name={key}
            schema={childSchema}
            root={schema}
            value={childValue}
            onChange={(next) => onChange(setPath(value, [key], next))}
          />
        );
      })}
    </div>
  );
}
